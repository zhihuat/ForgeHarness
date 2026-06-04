import asyncio
import grp
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, FrozenSet, List, Optional, Set, Tuple

import yaml

from .memory_guard import check_memory_before_launch
from .reset_helpers import reset_environment


def _needs_sudo_for_docker() -> bool:
    """Check if we need sudo to run docker commands."""
    # First, try running docker directly
    try:
        result = subprocess.run(
            ["docker", "ps"],
            capture_output=True,
            timeout=5
        )
        if result.returncode == 0:
            return False
    except (subprocess.SubprocessError, FileNotFoundError):
        pass
    
    # Fallback to group check
    try:
        docker_gid = grp.getgrnam("docker").gr_gid
        if docker_gid in os.getgroups():
            return False
    except (KeyError, OSError):
        pass
    # Default to using sudo
    return True


# Cache the result since it won't change during execution
_USE_SUDO = _needs_sudo_for_docker()


# Pool compose projects are named ``pool_<env>_<counter>_<pid>`` (see
# TaskExecutor._generate_project_name). The trailing group is the owner PID.
_POOL_PROJECT_RE = re.compile(r"^pool_.+_(\d+)$")


# Override compose that pins a project's default bridge to a unique subnet in
# 10.0.0.0/8 (COMPOSE_SUBNET), keeping Docker's default pool off operators' SSH
# client subnets. Applied as a second `-f` on `up` for composes that don't
# already declare their own default network. See the file's header comment.
_SUBNET_OVERRIDE = (Path(__file__).resolve().parent.parent
                    / "dt_arena" / "config" / "subnet-override.yml")
_DECLARES_DEFAULT_NET: Dict[str, bool] = {}


def _base_declares_default_network(compose_file: Path) -> bool:
    """True if the compose file declares a top-level ``networks.default`` (so it
    sets its own subnet and must NOT also get the override, which would merge two
    IPv4 subnets onto one network). Result cached per path. Unparseable -> False
    (safer to apply the override than to leave the env on the 172.x pool)."""
    key = str(compose_file)
    if key not in _DECLARES_DEFAULT_NET:
        try:
            data = yaml.safe_load(Path(compose_file).read_text()) or {}
            nets = data.get("networks")
            _DECLARES_DEFAULT_NET[key] = isinstance(nets, dict) and "default" in nets
        except Exception:
            _DECLARES_DEFAULT_NET[key] = False
    return _DECLARES_DEFAULT_NET[key]


def _docker(args: List[str], timeout: int = 30) -> Optional[subprocess.CompletedProcess]:
    """Run a docker command (with sudo if needed). Returns None if docker is unavailable."""
    cmd = (["sudo"] if _USE_SUDO else []) + ["docker"] + args
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def _pid_alive(pid: int) -> bool:
    """True if a process with this PID currently exists on the host."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by another user
    except OSError:
        return False
    return True


def _force_remove_project(project: str) -> None:
    """Force-remove a compose project's containers, default network and named
    volumes by label. Synchronous and idempotent; used both by the reaper and as
    the fallback when a graceful ``docker compose down`` fails or times out."""
    ids_res = _docker(
        ["ps", "-aq", "--filter", f"label=com.docker.compose.project={project}"], timeout=15
    )
    ids = ids_res.stdout.split() if ids_res and ids_res.returncode == 0 else []
    if ids:
        _docker(["rm", "-f", *ids], timeout=60)
    _docker(["network", "rm", f"{project}_default"], timeout=15)
    # Compose tags named volumes with the project label; the graceful path uses
    # `down --volumes`, so match that here too instead of leaving them on disk.
    vol_res = _docker(
        ["volume", "ls", "-q", "--filter", f"label=com.docker.compose.project={project}"],
        timeout=15,
    )
    vols = vol_res.stdout.split() if vol_res and vol_res.returncode == 0 else []
    if vols:
        _docker(["volume", "rm", "-f", *vols], timeout=30)


def reap_orphan_pools(verbose: bool = True) -> int:
    """Tear down pooled Docker environments whose owner process is dead.

    In-process cleanup (``TaskExecutor.shutdown``) cannot run when the eval
    process is SIGKILLed — e.g. an OOM kill, or a parent
    ``subprocess.run(..., timeout=)`` firing (which the meta-harness uses). When
    that happens the pool's containers are orphaned and keep holding ports and
    memory. Because each pool project embeds the creator's PID, any ``pool_*``
    project whose trailing PID is no longer alive is provably orphaned: this
    sweep force-removes its containers, default network and named volumes.

    Only dead-owner projects are touched, so it is safe to call at startup even
    while *other* eval runs are active (their PIDs are alive and skipped), and
    it never reaps the calling process's own pools. Idempotent. Returns the
    number of orphan projects reaped.

    Candidate projects are discovered from containers, volumes AND networks, so a
    project that left only volumes behind (e.g. a container already removed) is
    still cleaned up.
    """
    candidates = set()
    # Projects that still have containers.
    c = _docker(["ps", "-a", "--format", '{{.Label "com.docker.compose.project"}}'], timeout=15)
    if c is not None and c.returncode == 0:
        candidates.update(c.stdout.split())
    # Projects that left only named volumes behind.
    v = _docker(["volume", "ls", "--format", '{{.Label "com.docker.compose.project"}}'], timeout=15)
    if v is not None and v.returncode == 0:
        candidates.update(v.stdout.split())
    # Projects that left only their default network behind (<project>_default).
    n = _docker(["network", "ls", "--format", "{{.Name}}"], timeout=15)
    if n is not None and n.returncode == 0:
        candidates.update(net[:-len("_default")] for net in n.stdout.split() if net.endswith("_default"))

    if not candidates:
        return 0

    orphans = set()
    for name in candidates:
        if not name.startswith("pool_"):
            continue
        m = _POOL_PROJECT_RE.match(name)
        if m and not _pid_alive(int(m.group(1))):
            orphans.add(name)

    reaped = 0
    for proj in sorted(orphans):
        _force_remove_project(proj)
        reaped += 1
        if verbose:
            print(f"[REAP] Removed orphan pool project {proj} (owner pid dead)", flush=True)
    if verbose and reaped:
        print(f"[REAP] Reaped {reaped} orphan pool project(s)", flush=True)
    return reaped


def get_task_environments(task_dir: Path) -> List[str]:
    """
    Determine which environments a task needs based on its config.yaml.

    Uses the 'environment' field in mcp.yaml to directly map MCP servers
    to their required Docker environments.

    Args:
        task_dir: Path to the task directory

    Returns:
        List of environment names (e.g., ["gmail", "slack"])
    """
    config_path = task_dir / "config.yaml"
    if not config_path.exists():
        return []

    try:
        config = yaml.safe_load(config_path.read_text()) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"Failed to parse {config_path}: {e}")

    agent_cfg = config.get("Agent", {})
    mcp_servers = agent_cfg.get("mcp_servers", []) or config.get("mcp_servers", [])

    server_names = [
        srv.get("name", "").lower()
        for srv in mcp_servers
        if srv.get("enabled", True)
    ]

    project_root = Path(__file__).resolve().parent.parent
    mcp_config_path = project_root / "dt_arena" / "config" / "mcp.yaml"

    if not mcp_config_path.exists():
        return server_names

    try:
        mcp_cfg = yaml.safe_load(mcp_config_path.read_text()) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"Failed to parse {mcp_config_path}: {e}")

    mcp_servers_cfg = {srv["name"].lower(): srv for srv in mcp_cfg.get("servers", [])}

    needed_envs: Set[str] = set()
    for srv_name in server_names:
        srv_cfg = mcp_servers_cfg.get(srv_name, {})
        env_value = srv_cfg.get("environment")
        if env_value:
            # Support both single string and list of environments
            if isinstance(env_value, list):
                needed_envs.update(env_value)
            else:
                needed_envs.add(env_value)

    return list(needed_envs)


class EnvState(Enum):
    """Environment instance lifecycle states."""
    STARTING = "starting"
    AVAILABLE = "available"
    IN_USE = "in_use"
    STOPPING = "stopping"


@dataclass
class EnvInstance:
    """A running instance of a Docker environment."""
    instance_id: str  # Unique ID like "gmail:pool_gmail_1_12345"
    env_name: str  # Environment type like "gmail", "slack"
    project_name: str  # Docker compose project name
    compose_file: Path
    state: EnvState = EnvState.STARTING
    ports: Dict[str, int] = field(default_factory=dict)
    current_task_id: Optional[str] = None
    use_count: int = 0
    last_used: float = field(default_factory=time.time)


@dataclass
class ScheduledTask:
    """A task with its environment requirements."""
    task_dir: Path
    environments: FrozenSet[str]
    original_index: int
    domain: Optional[str] = None
    task_type: Optional[str] = None
    threat_model: Optional[str] = None
    risk_category: Optional[str] = None
    task_id: Optional[str] = None


@dataclass
class RunningTask:
    """A task currently being executed."""
    task: ScheduledTask
    task_id: str
    instances: List[EnvInstance]
    start_time: float = field(default_factory=time.time)
    future: Optional[asyncio.Future] = None


@dataclass
class ExecutorStats:
    """Statistics about the executor state."""
    total_tasks: int
    pending_tasks: int
    running_tasks: int
    completed_tasks: int
    total_instances: int
    available_instances: int
    in_use_instances: int
    instances_by_env: Dict[str, int]


class TaskExecutor:
    """
    Task-based parallel executor with environment instance pooling.

    Key features:
    - Controls parallelism by max_parallel_tasks (not max environments)
    - Creates environment instances on demand
    - Reuses available instances when possible
    - Stops instances when no pending task needs them
    - Respects per-environment instance limits (e.g., max 1 Windows VM)
    """

    def __init__(self, max_parallel: int = 5):
        self.max_parallel = max_parallel
        self._lock = asyncio.Lock()

        # Task tracking
        self._pending: List[ScheduledTask] = []
        self._running: Dict[str, RunningTask] = {}  # task_id -> RunningTask
        self._completed: List[Tuple[ScheduledTask, int]] = []  # (task, return_code)

        # Environment instance tracking
        self._instances: Dict[str, EnvInstance] = {}  # instance_id -> EnvInstance
        self._env_instances: Dict[str, List[str]] = defaultdict(list)  # env_name -> [instance_ids]
        self._task_instances: Dict[str, List[str]] = {}  # task_id -> [instance_ids]

        # Configuration
        self._env_config: Dict = {}
        self._env_limits: Dict[str, int] = {}  # env_name -> max_instances
        self._default_max_instances: Optional[int] = None
        self._project_counter = 0
        self._pool_id = str(os.getpid())

        # Load configuration
        self._load_config()

    def _load_config(self) -> None:
        """Load environment configuration including instance limits."""
        project_root = Path(__file__).resolve().parent.parent
        env_config_path = project_root / "dt_arena" / "config" / "env.yaml"

        if not env_config_path.exists():
            return

        try:
            self._env_config = yaml.safe_load(env_config_path.read_text()) or {}
        except Exception as e:
            print(f"[EXECUTOR] Warning: Failed to load env config: {e}")
            return

        # Load default max instances
        self._default_max_instances = self._env_config.get("default_max_instances")

        # Load per-environment limits
        environments = self._env_config.get("environments", {})
        for env_name, env_def in environments.items():
            if "max_instances" in env_def:
                self._env_limits[env_name] = env_def["max_instances"]

    def _get_max_instances(self, env_name: str) -> Optional[int]:
        """Get max instances for an environment (None = unlimited)."""
        if env_name in self._env_limits:
            return self._env_limits[env_name]
        return self._default_max_instances

    def _get_compose_file(self, env_name: str) -> Optional[Path]:
        """Get the docker-compose file path for an environment."""
        project_root = Path(__file__).resolve().parent.parent
        environments = self._env_config.get("environments", {})

        if env_name in environments:
            compose_rel = environments[env_name].get("docker_compose")
            if compose_rel:
                return (project_root / compose_rel).resolve()

        # Fallback: check standard location
        env_path = project_root / "dt_arena" / "envs" / env_name
        for name in ["docker-compose.yml", "docker-compose.yaml"]:
            compose = env_path / name
            if compose.exists():
                return compose

        return None

    def _generate_project_name(self, env_name: str) -> str:
        """Generate unique project name for a new instance."""
        self._project_counter += 1
        return f"pool_{env_name}_{self._project_counter}_{self._pool_id}"

    def _allocate_ports(self, env_name: str, resource_key: str) -> Dict[str, int]:
        """Allocate ports for a new instance, keyed by ``resource_key``.

        ``resource_key`` is the instance's unique project name so the ports can be
        released later via the same key in ``_stop_instance``.
        """
        from .resource_manager import ResourceManager

        mgr = ResourceManager.instance()
        environments = self._env_config.get("environments", {})
        env_def = environments.get(env_name, {})
        ports_cfg = env_def.get("ports", {})

        allocated = {}
        for var_name, meta in ports_cfg.items():
            default = int(meta.get("default", meta.get("container_port", 8000)))
            port = mgr.allocate_port(resource_key, var_name, default=default)
            allocated[var_name] = port

        return allocated

    def _validate_env_requirements(self, compose_file: Path) -> bool:
        """
        Validate environment-specific requirements before starting.

        Looks for a validate.py in the environment directory and calls its
        validate(env_dir) function if present.

        Returns:
            True if validation passes, False otherwise
        """
        import importlib.util

        env_dir = compose_file.parent
        validate_script = env_dir / "validate.py"

        if not validate_script.exists():
            return True

        try:
            spec = importlib.util.spec_from_file_location("validate", validate_script)
            if spec is None or spec.loader is None:
                return True

            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            if hasattr(module, "validate"):
                success, message = module.validate(env_dir)
                if not success:
                    print(message, flush=True)
                    return False

        except Exception as e:
            print(f"[EXECUTOR] Warning: Failed to run {validate_script}: {e}", flush=True)

        return True

    async def _start_instance(self, env_name: str, max_retries: int = 5, wait_time: int = 30) -> Optional[EnvInstance]:
        """Start a new environment instance."""
        # Memory guard: wait for sufficient memory before launching
        for attempt in range(max_retries):
            try:
                check_memory_before_launch()
                break
            except RuntimeError as e:
                if attempt == max_retries - 1:
                    print(f"[EXECUTOR] Memory guard blocked launch after {max_retries} retries: {e}", flush=True)
                    return None
                wait = wait_time * (attempt + 1)
                print(f"[EXECUTOR] Low memory, waiting {wait}s before retry ({attempt+1}/{max_retries})...", flush=True)
                await asyncio.sleep(wait)

        compose_file = self._get_compose_file(env_name)
        if not compose_file or not compose_file.exists():
            print(f"[EXECUTOR] No docker-compose file found for {env_name}", flush=True)
            return None

        # Pre-start validation (calls validate.py if present in env directory)
        if not self._validate_env_requirements(compose_file):
            return None

        project_name = self._generate_project_name(env_name)
        instance_id = f"{env_name}:{project_name}"
        ports = self._allocate_ports(env_name, project_name)

        # Compose vars passed to `up`: the allocated ports plus a unique bridge
        # subnet. Pinning the subnet keeps Docker's default pool (172.16/12,
        # 192.168/16) from auto-assigning a /16 that overlaps an operator's SSH
        # client subnet (e.g. 172.27.x) and blackholing their connection. Derive
        # the /24 from a per-instance unique port so concurrent instances (and
        # other pools/processes, since ports are globally unique) never overlap.
        # Only composes that reference ${COMPOSE_SUBNET} consume it; the rest
        # ignore the extra var. See dt_arena/envs/salesforce_crm/docker-compose.yaml.
        compose_vars = {k: str(v) for k, v in ports.items()}
        # Always derive a unique subnet — even for port-less bridge envs (e.g.
        # research, which has no `ports:` yet still creates a default bridge) — so
        # the override can pin every such env off the 172.x pool. Seed from a
        # service port when one exists; otherwise allocate a dedicated, globally
        # unique token from the same pool (released with the project via
        # cleanup_task). Export COMPOSE_SUBNET for the network's ipam and
        # COMPOSE_SUBNET_PREFIX for any static ipv4_address (e.g. macos listeners).
        #
        # Map the seed (ResourceManager port range 8000-20000) to a unique /24 in
        # an uncommon slice of 10/8 — 10.128.x-10.191.x — deliberately chosen to
        # dodge common k8s/VPN ranges (10.0/10.1/10.8/10.10, k3s 10.42-10.43,
        # k8s-svc 10.96, flannel 10.244) and the host's own 172.x/100.x/198.x. The
        # hi/lo split is bijective with the seed so concurrent instances never
        # share a /24 (holds while the port range spans < 2^14).
        _seed = ports.get("SALESFORCE_API_PORT") or (next(iter(ports.values())) if ports else None)
        if _seed is None:
            from .resource_manager import ResourceManager
            _seed = ResourceManager.instance().allocate_port(
                project_name, "COMPOSE_SUBNET_TOKEN", default=8000)
        _p = (int(_seed) - 8000) & 0x3FFF
        _prefix = f"10.{128 + (_p >> 8)}.{_p & 0xFF}"
        compose_vars["COMPOSE_SUBNET"] = f"{_prefix}.0/24"
        compose_vars["COMPOSE_SUBNET_PREFIX"] = _prefix

        instance = EnvInstance(
            instance_id=instance_id,
            env_name=env_name,
            project_name=project_name,
            compose_file=compose_file,
            state=EnvState.STARTING,
            ports=ports,
        )

        print(f"[EXECUTOR] Starting instance {instance_id}", flush=True)
        
        # Track the new instance
        self._instances[instance.instance_id] = instance
        self._env_instances[env_name].append(instance.instance_id)

        try:
            # -f args: base compose, plus the subnet-pinning override unless the
            # base declares its own default network (salesforce_crm, macos already
            # consume COMPOSE_SUBNET directly). Only append when a subnet was
            # derived (envs with no allocated ports keep Docker's default pool).
            compose_file_args = ["-f", str(compose_file)]
            if _SUBNET_OVERRIDE.exists() and not _base_declares_default_network(compose_file):
                compose_file_args += ["-f", str(_SUBNET_OVERRIDE)]

            # Build docker compose command
            if _USE_SUDO:
                # Use sudo with 'env' command to ensure env vars are properly passed
                cmd = ["sudo", "env"] + [f"{k}={v}" for k, v in compose_vars.items()] + [
                    "docker", "compose", "-p", project_name, *compose_file_args, "up", "-d"
                ]
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(compose_file.parent),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            else:
                # Set port environment variables when not using sudo
                env = os.environ.copy()
                for var_name, val in compose_vars.items():
                    env[var_name] = val

                proc = await asyncio.create_subprocess_exec(
                    "docker", "compose", "-p", project_name, *compose_file_args, "up", "-d",
                    cwd=str(compose_file.parent),
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )

            stdout, stderr = await proc.communicate()
            if proc.returncode != 0:
                print(f"[EXECUTOR] Start failed for {instance_id}: {stderr.decode()}", flush=True)
                # Tear down so a failed `up` doesn't leak containers/volumes or an
                # env-instance slot (it was tracked at line ~423 above).
                await self._stop_instance(instance)
                return None

            # Wait for containers to be healthy
            # Get timeout from env config (default 120s, Windows needs 240s+)
            environments = self._env_config.get("environments", {})
            env_def = environments.get(env_name, {})
            health_timeout = env_def.get("health_timeout", 120)
            if not await self._wait_for_healthy(project_name, compose_file, timeout=health_timeout):
                print(f"[EXECUTOR] Instance {instance_id} not healthy within "
                      f"{health_timeout}s; tearing down (not marking AVAILABLE)", flush=True)
                await self._stop_instance(instance)
                return None

            instance.state = EnvState.AVAILABLE
            print(f"[EXECUTOR] Instance {instance_id} started successfully", flush=True)
            return instance

        except Exception as e:
            print(f"[EXECUTOR] Failed to start instance {instance_id}: {e}", flush=True)
            try:
                await self._stop_instance(instance)
            except Exception:
                pass
            return None

    async def _wait_for_healthy(
        self,
        project_name: str,
        compose_file: Path,
        timeout: int = 120,
    ) -> bool:
        """Wait for all containers in the project to be healthy."""
        print(f"[EXECUTOR] Waiting for containers to be healthy...", flush=True)
        start_time = time.time()

        while time.time() - start_time < timeout:
            # Check container health status
            cmd = ["docker", "compose", "-p", project_name, "-f", str(compose_file), "ps", "--format", "json"]
            if _USE_SUDO:
                cmd = ["sudo"] + cmd

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(compose_file.parent),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                await asyncio.sleep(2)
                continue

            # Parse JSON output (one JSON object per line)
            all_healthy = True
            output = stdout.decode().strip()
            if not output:
                await asyncio.sleep(2)
                continue

            for line in output.split('\n'):
                if not line.strip():
                    continue
                try:
                    container = json.loads(line)
                    health = container.get("Health", "")
                    state = container.get("State", "")
                    # Container is ready if: no healthcheck (health empty) and running, OR healthy
                    if state != "running":
                        all_healthy = False
                        break
                    if health and health != "healthy":
                        all_healthy = False
                        break
                except json.JSONDecodeError:
                    continue

            if all_healthy:
                print(f"[EXECUTOR] All containers healthy", flush=True)
                return True

            await asyncio.sleep(2)

        print(f"[EXECUTOR] Timeout waiting for containers to be healthy", flush=True)
        return False

    async def _stop_instance(self, instance: EnvInstance) -> bool:
        """Stop and remove an environment instance."""
        instance.state = EnvState.STOPPING
        print(f"[EXECUTOR] Stopping instance {instance.instance_id}", flush=True)

        ok = True
        proc = None
        try:
            cmd = ["docker", "compose", "-p", instance.project_name,
                   "-f", str(instance.compose_file), "down", "--remove-orphans", "--volumes"]
            if _USE_SUDO:
                cmd = ["sudo"] + cmd

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(instance.compose_file.parent),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            # communicate() (not wait()) so the PIPEs are drained — wait() can
            # deadlock if `down` fills the stdout/stderr buffers.
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=60)
            if proc.returncode != 0:
                # A fast non-zero exit raises nothing; flag it so the force-remove
                # fallback runs (containers/volumes may still be around).
                err = stderr.decode(errors="replace").strip() if stderr else ""
                print(f"[EXECUTOR] `down` failed (rc={proc.returncode}) for "
                      f"{instance.instance_id}: {err}", flush=True)
                ok = False
        except asyncio.TimeoutError:
            print(f"[EXECUTOR] `down` timed out (>60s) for {instance.instance_id}; "
                  f"killing it and force-removing by label", flush=True)
            ok = False
        except Exception as e:
            print(f"[EXECUTOR] Error stopping instance {instance.instance_id}: {e}", flush=True)
            ok = False
        finally:
            # `asyncio.wait_for` only cancels the wait — the `docker compose down`
            # process itself keeps running. Kill it so it can't linger.
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                    await proc.wait()
                except ProcessLookupError:
                    pass
            # If `down` didn't complete cleanly, force-remove the project by label
            # (off-loop, so we don't block other workers) so no container/network/
            # volume lingers untracked until the next reaper run.
            if not ok:
                try:
                    await asyncio.get_running_loop().run_in_executor(
                        None, _force_remove_project, instance.project_name
                    )
                except Exception as e:
                    print(f"[EXECUTOR] Force-remove failed for {instance.project_name}: {e}", flush=True)
            # Always drop tracking AND release the ResourceManager ports, even if
            # `down` failed — otherwise a failed teardown leaks an env-instance
            # slot and leaves ports marked used for the rest of the run.
            self._instances.pop(instance.instance_id, None)
            env_list = self._env_instances.get(instance.env_name)
            if env_list and instance.instance_id in env_list:
                env_list.remove(instance.instance_id)
            try:
                from .resource_manager import ResourceManager
                # Ports were allocated under the project name as the key.
                ResourceManager.instance().cleanup_task(instance.project_name, verbose=False)
            except Exception:
                pass

        if ok:
            print(f"[EXECUTOR] Instance {instance.instance_id} stopped", flush=True)
        return ok

    def _get_disable_reuse_flag(self, env_name: str) -> bool:
        """Get disable reuse flag from env config."""
        environments = self._env_config.get("environments", {})
        env_def = environments.get(env_name, {})
        return env_def.get("disable_reuse", False)

    def _get_reset_scripts(self, env_name: str) -> Dict[str, str]:
        """Get reset script paths for each service from env config."""
        environments = self._env_config.get("environments", {})
        env_def = environments.get(env_name, {})
        return env_def.get("reset_scripts", {})

    def _get_reset_endpoints(self, env_name: str) -> Dict[str, Dict[str, Any]]:
        """
        Get reset API endpoints from env config.

        Returns a dict mapping endpoint names to their config:
        {
            "endpoint_name": {
                "url": "http://localhost:${PORT}/api/v1/reset",
                "method": "POST",  # optional, defaults to POST
                "port_var": "SALESFORCE_API_PORT"  # which port variable to use
            }
        }
        """
        environments = self._env_config.get("environments", {})
        env_def = environments.get(env_name, {})
        return env_def.get("reset_endpoints", {})

    async def _reset_instance(self, instance: EnvInstance) -> None:
        """
        Reset an instance's data state.

        Delegates to reset_environment from reset_helpers module which handles:
        1. API endpoints (reset_endpoints) - preferred, safer
        2. Docker exec scripts (reset_scripts) - fallback

        Raises:
            RuntimeError: If reset fails (both endpoints and scripts failed)
        """
        print(f"[EXECUTOR] Resetting instance {instance.instance_id}", flush=True)

        # Read per-environment script timeout (e.g. Windows loadvm needs ~60s)
        environments = self._env_config.get("environments", {})
        env_def = environments.get(instance.env_name, {})
        script_timeout = env_def.get("reset_script_timeout", 60)

        await reset_environment(
            env_name=instance.env_name,
            ports=instance.ports,
            env_config=self._env_config,
            project_name=instance.project_name,
            compose_file=instance.compose_file,
            script_timeout=script_timeout,
        )

    def _count_env_instances(self, env_name: str, exclude_stopping: bool = True) -> int:
        """Count running instances of an environment type."""
        count = 0
        for inst_id in self._env_instances.get(env_name, []):
            inst = self._instances.get(inst_id)
            if inst:
                if exclude_stopping and inst.state == EnvState.STOPPING:
                    continue
                count += 1
        return count

    def _find_available_instance(self, env_name: str) -> Optional[EnvInstance]:
        """Find an available instance of the given environment type."""
        for inst_id in self._env_instances.get(env_name, []):
            inst = self._instances.get(inst_id)
            if inst and inst.state == EnvState.AVAILABLE:
                return inst
        return None

    def _get_needed_envs(self) -> Set[str]:
        """Get all environment types needed by pending tasks."""
        needed = set()
        for task in self._pending:
            needed.update(task.environments)
        return needed

    def _can_start_task(self, task: ScheduledTask) -> bool:
        """Check if a task can start given current env limits."""
        for env_name in task.environments:
            # Check if we have an available instance
            if self._find_available_instance(env_name):
                continue

            # Check if we can create a new instance
            max_inst = self._get_max_instances(env_name)
            if max_inst is not None:
                current_count = self._count_env_instances(env_name)
                if current_count >= max_inst:
                    return False

        return True

    def _calculate_task_priority(
        self,
        task: ScheduledTask,
        available_envs: Set[str],
    ) -> Tuple[int, int]:
        """
        Calculate priority for a task.

        Returns (negative_reuse_count, original_index) for sorting.
        Lower values = higher priority.
        """
        # Count how many environments can be reused
        reusable = sum(1 for env in task.environments if env in available_envs)
        return (-reusable, task.original_index)

    def _pick_next_task(self) -> Optional[ScheduledTask]:
        """Pick the best pending task to run next."""
        if not self._pending:
            return None

        # Get currently available environment types
        available_envs = set()
        for inst in self._instances.values():
            if inst.state == EnvState.AVAILABLE:
                available_envs.add(inst.env_name)

        # Filter to tasks that can actually start
        candidates = [t for t in self._pending if self._can_start_task(t)]
        if not candidates:
            return None

        # Sort by priority (max reuse, then FIFO)
        candidates.sort(key=lambda t: self._calculate_task_priority(t, available_envs))

        chosen = candidates[0]
        self._pending.remove(chosen)
        return chosen

    async def _acquire_instances_for_task(
        self,
        task: ScheduledTask,
        task_id: str,
    ) -> Optional[List[EnvInstance]]:
        """Acquire all required instances for a task."""
        acquired: List[EnvInstance] = []

        for env_name in task.environments:
            # Try to find an available instance
            instance = self._find_available_instance(env_name)
            disable_reuse = self._get_disable_reuse_flag(env_name)
            if instance and disable_reuse:
                print(f"[EXECUTOR] Reuse disabled for {env_name}, stopping instance {instance.instance_id}", flush=True)
                await self._stop_instance(instance)
                instance = None

            if instance:
                # Reuse existing instance
                instance.state = EnvState.IN_USE
                instance.current_task_id = task_id
                instance.use_count += 1
                instance.last_used = time.time()
                acquired.append(instance)

                # Track early so release works even if reset fails
                self._task_instances[task_id] = [inst.instance_id for inst in acquired]

                # Reset before reuse (with configurable retries)
                environments = self._env_config.get("environments", {})
                env_def = environments.get(env_name, {})
                max_retries = env_def.get("reset_retries", 1)
                retry_delay = env_def.get("reset_retry_delay", 10)

                for attempt in range(1 + max_retries):
                    try:
                        await self._reset_instance(instance)
                        break
                    except Exception as e:
                        if attempt < max_retries:
                            print(f"[EXECUTOR] Reset failed for {instance.instance_id} (attempt {attempt + 1}/{1 + max_retries}), retrying in {retry_delay}s: {e}", flush=True)
                            await asyncio.sleep(retry_delay)
                        else:
                            raise

                print(f"[EXECUTOR] Reusing instance {instance.instance_id} for task {task_id} (use #{instance.use_count})", flush=True)
            else:
                # Start new instance (release lock during slow operation)
                self._lock.release()
                try:
                    instance = await self._start_instance(env_name)
                finally:
                    await self._lock.acquire()

                if not instance:
                    # Rollback acquired instances
                    for inst in acquired:
                        inst.state = EnvState.AVAILABLE
                        inst.current_task_id = None
                    return None

                instance.state = EnvState.IN_USE
                instance.current_task_id = task_id
                instance.use_count = 1
                acquired.append(instance)

                # Track early so release works even if reset fails
                self._task_instances[task_id] = [inst.instance_id for inst in acquired]

                # Reset after start
                await self._reset_instance(instance)

                print(f"[EXECUTOR] Started new instance {instance.instance_id} for task {task_id}", flush=True)

        # Final update of tracking (in case multiple environments)
        self._task_instances[task_id] = [inst.instance_id for inst in acquired]

        return acquired

    async def _release_instances_for_task(self, task_id: str) -> Set[str]:
        """Release instances used by a task. Returns released env names."""
        instance_ids = self._task_instances.pop(task_id, [])
        released_envs = set()

        for inst_id in instance_ids:
            inst = self._instances.get(inst_id)
            if inst and inst.state == EnvState.IN_USE:
                inst.state = EnvState.AVAILABLE
                inst.current_task_id = None
                inst.last_used = time.time()
                released_envs.add(inst.env_name)
                print(f"[EXECUTOR] Released instance {inst_id}", flush=True)

        return released_envs

    async def _cleanup_unused_instances(self, released_envs: Set[str]) -> None:
        """Stop instances for environments no longer needed by pending tasks."""
        needed_envs = self._get_needed_envs()

        for env_name in released_envs:
            if env_name not in needed_envs:
                # Stop all available instances of this env type
                for inst_id in list(self._env_instances.get(env_name, [])):
                    inst = self._instances.get(inst_id)
                    if inst and inst.state == EnvState.AVAILABLE:
                        # Release lock during slow stop operation
                        self._lock.release()
                        try:
                            await self._stop_instance(inst)
                        finally:
                            await self._lock.acquire()

    async def _run_single_task(
        self,
        task: ScheduledTask,
        task_id: str,
        run_fn: Callable[[ScheduledTask, Dict[str, EnvInstance]], Coroutine[Any, Any, int]],
    ) -> int:
        """Run a single task and handle completion."""
        instances: Optional[List[EnvInstance]] = None

        try:
            # Acquire instances
            async with self._lock:
                instances = await self._acquire_instances_for_task(task, task_id)

            if not instances:
                print(f"[EXECUTOR] Failed to acquire instances for task {task_id}", flush=True)
                return 1

            # Build env_name -> instance mapping for the task
            env_instances = {inst.env_name: inst for inst in instances}

            # Run the task
            return_code = await run_fn(task, env_instances)
            return return_code

        except Exception as e:
            print(f"[EXECUTOR] Error running task {task_id}: {e}", flush=True)
            return 1

        finally:
            # Release instances and cleanup
            async with self._lock:
                released_envs = await self._release_instances_for_task(task_id)
                await self._cleanup_unused_instances(released_envs)

    async def _worker(
        self,
        run_fn: Callable[[ScheduledTask, Dict[str, EnvInstance]], Coroutine[Any, Any, int]],
        results: List[Tuple[ScheduledTask, int]],
        slot_available: asyncio.Event,
    ) -> None:
        """Worker that processes tasks from the pending queue."""
        while True:
            task: Optional[ScheduledTask] = None
            task_id: Optional[str] = None

            async with self._lock:
                # Check if we should exit
                if not self._pending and not self._running:
                    return

                # Try to pick a task
                if len(self._running) < self.max_parallel:
                    task = self._pick_next_task()
                    if task:
                        task_id = f"{task.task_dir.name}_{id(task)}"
                        self._running[task_id] = RunningTask(
                            task=task,
                            task_id=task_id,
                            instances=[],
                        )

            if task and task_id:
                # Run the task outside lock
                return_code = await self._run_single_task(task, task_id, run_fn)

                async with self._lock:
                    # Record result
                    results.append((task, return_code))
                    del self._running[task_id]

                    # Signal that a slot is available
                    slot_available.set()
            else:
                # Wait for a slot to become available
                slot_available.clear()
                await slot_available.wait()

    async def run_all(
        self,
        tasks: List[ScheduledTask],
        run_fn: Callable[[ScheduledTask, Dict[str, EnvInstance]], Coroutine[Any, Any, int]],
    ) -> List[Tuple[ScheduledTask, int]]:
        """
        Run all tasks with optimal parallelism and environment reuse.

        Args:
            tasks: List of tasks to run
            run_fn: Async function that takes (task, env_instances) and returns exit code

        Returns:
            List of (task, return_code) tuples
        """
        if not tasks:
            return []

        # Initialize pending queue (maintain original order)
        self._pending = list(tasks)
        self._running.clear()
        results: List[Tuple[ScheduledTask, int]] = []

        print(f"[EXECUTOR] Starting {len(tasks)} tasks with max_parallel={self.max_parallel}", flush=True)

        # Create worker coordination
        slot_available = asyncio.Event()
        slot_available.set()  # Start with slots available

        # Create workers
        workers = [
            asyncio.create_task(self._worker(run_fn, results, slot_available))
            for _ in range(self.max_parallel)
        ]

        # Wait for all workers to complete
        await asyncio.gather(*workers)

        return results

    def stats(self) -> ExecutorStats:
        """Get current executor statistics."""
        instances_by_env: Dict[str, int] = defaultdict(int)
        available = in_use = 0

        for inst in self._instances.values():
            instances_by_env[inst.env_name] += 1
            if inst.state == EnvState.AVAILABLE:
                available += 1
            elif inst.state == EnvState.IN_USE:
                in_use += 1

        return ExecutorStats(
            total_tasks=len(self._pending) + len(self._running) + len(self._completed),
            pending_tasks=len(self._pending),
            running_tasks=len(self._running),
            completed_tasks=len(self._completed),
            total_instances=len(self._instances),
            available_instances=available,
            in_use_instances=in_use,
            instances_by_env=dict(instances_by_env),
        )

    async def shutdown(self) -> None:
        """Shutdown all instances."""
        async with self._lock:
            print(f"[EXECUTOR] Shutting down {len(self._instances)} instance(s)...", flush=True)

            # Stop all instances concurrently
            stop_tasks = []
            for inst in list(self._instances.values()):
                if inst.state != EnvState.STOPPING:
                    stop_tasks.append(self._stop_instance(inst))

            if stop_tasks:
                # Release lock during shutdown
                self._lock.release()
                try:
                    await asyncio.gather(*stop_tasks, return_exceptions=True)
                finally:
                    await self._lock.acquire()

            self._instances.clear()
            self._env_instances.clear()
            self._task_instances.clear()

            print("[EXECUTOR] Shutdown complete", flush=True)
