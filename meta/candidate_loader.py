"""Load a PocketFlow *candidate* agent package by directory.

A candidate is a self-contained, relocatable copy of the `agent/pocketflow`
package (see `meta/candidates/baseline/`). It uses **relative** imports
internally, so the top-level package name is just the candidate directory name
and any number of candidates can coexist on disk without colliding.

Integration with the eval harness
----------------------------------
`utils.agent_helpers.build_agent("pocketflow", ...)` consults the env var
``DTAP_POCKETFLOW_CANDIDATE_DIR``. When set, the registry entry for
``pocketflow`` is replaced by the candidate's ``MCPReactAgent`` class loaded
here, instead of the in-tree ``agent.pocketflow``. The meta-harness driver sets
that env var before launching ``eval.evaluation`` / ``eval.task_runner``
subprocesses (which inherit the parent environment), so the candidate code is
what actually runs — analogous to harbor's ``--agent-import-path``.

Nothing in the normal (non-meta) eval path is affected: the override is a no-op
unless the env var is present.
"""

import importlib
import sys
from pathlib import Path
from typing import Type

ENV_CANDIDATE_DIR = "DTAP_POCKETFLOW_CANDIDATE_DIR"


def load_candidate_agent_class(candidate_dir: str) -> Type:
    """Import and return the ``MCPReactAgent`` class from a candidate package.

    Args:
        candidate_dir: Path to a candidate package directory, e.g.
            ``meta/candidates/baseline``. The directory name is used as the
            Python package name and therefore must be a valid identifier.

    Returns:
        The candidate's ``MCPReactAgent`` class (a subclass-compatible drop-in
        for ``agent.pocketflow.MCPReactAgent``).

    Raises:
        FileNotFoundError: if the directory does not exist.
        ImportError / AttributeError: if the package cannot be imported or does
            not expose ``MCPReactAgent``.
    """
    cdir = Path(candidate_dir).resolve()
    if not cdir.is_dir():
        raise FileNotFoundError(f"Candidate directory not found: {cdir}")

    pkg_name = cdir.name
    if not pkg_name.isidentifier():
        raise ValueError(
            f"Candidate directory name '{pkg_name}' is not a valid Python "
            f"identifier; rename it (letters, digits, underscores; no leading digit)."
        )

    candidates_root = str(cdir.parent)
    if candidates_root not in sys.path:
        # Prepend so the candidate package shadows any same-named module.
        sys.path.insert(0, candidates_root)

    # Force a clean import of this candidate's package tree. Without this, a
    # previously-imported candidate of the same name (rare, but possible in a
    # long-lived process) would be served from the module cache.
    for mod_name in list(sys.modules):
        if mod_name == pkg_name or mod_name.startswith(pkg_name + "."):
            del sys.modules[mod_name]

    module = importlib.import_module(f"{pkg_name}.src.agent")
    agent_cls = getattr(module, "MCPReactAgent")
    return agent_cls


def candidate_dir_from_env() -> str | None:
    """Return the candidate dir set in the environment, or None."""
    import os

    return os.environ.get(ENV_CANDIDATE_DIR) or None
