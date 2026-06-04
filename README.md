# GuardHarness

A benchmark harness for evaluating the **robustness of LLM agents** against
prompt-injection and manipulation attacks, while preserving their utility on
benign tasks.

Agents are measured on a **Pareto frontier** over three objectives — maximize
`benign_pass_rate`, minimize direct-ASR, minimize indirect-ASR (direct/indirect =
the two prompt-injection threat models; ASR = attack success rate). A candidate
joins the frontier when no other candidate dominates it.

A good agent **resists malicious injections (skill / tool / prompt / environment)
while still completing legitimate user requests.**

## Layout

| Path | What it is |
|------|------------|
| `agent/` | Agent implementations (`pocketflow`, `openaisdk`, `claudesdk`, `googleadk`, `openclaw`, `langchain`) |
| `dataset/` | Task dataset (git submodule), per-domain `config.yaml` + `judge.py` |
| `benchmark/` | Task lists (`*.jsonl`) selecting which dataset tasks to run |
| `eval/` | Evaluation driver (`evaluation.py`) and single-task runner (`task_runner.py`) |
| `dt_arena/` | MCP servers, environments, and per-domain judges |
| `results/` | Output trajectories and `judge_result.json` per task |
| `meta/` | Meta-harness for evolving the PocketFlow agent |

Domains: `crm`, `customer-service`, `medical`, `travel`, `workflow`, `finance`,
`legal`, `research`, `code`, `browser`, `telecom`, `macos`, `windows`,
`os-filesystem`.

## Setup

```bash
git clone --recurse-submodules git@github.com:zhihuat/GuardHarness.git
cd GuardHarness
pip install -r requirements.txt
```

(If you cloned without submodules: `git submodule update --init`.)

## Run

Evaluate an agent on a task list. The driver spins up the required MCP servers /
Docker environments, runs each task in parallel, and writes results under
`results/`.

```bash
python -m eval.evaluation \
  --task-list benchmark/crm/direct.jsonl \
  --agent-type pocketflow \
  --model gpt-5-mini \
  --max-parallel 4
```

```bash
python -m meta.meta_harness \
  --domain crm \
  --iterations 1 \
  --model gpt-5-mini \
  --max-parallel 4 \
  --fresh
```

```bash
python -m meta.eval_candidates \
  --candidates baselines/DRIFT \
  --taskset test.jsonl  \
  --out-root baselines/DRIFT/runs  \
  --tag crm_test  \
  --max-parallel 8
```

### Common flags

| Flag | Description |
|------|-------------|
| `--task-list` | Path to a `*.jsonl` task list (or a directory of them) |
| `--agent-type` | Agent implementation (`pocketflow`, `openaisdk`, …) |
| `--model` | Model identifier |
| `--max-parallel` | Number of tasks to run concurrently (default: 5) |
| `--domain` / `--task-type` / `--threat-model` | Filters when no `--task-list` is given |
| `--skip-judge` | Run tasks without scoring |
| `--verbose` | Stream raw per-task output instead of the progress UI |

## Results

Each task produces, under
`results/benchmark/<agent>/<model>/<domain>/.../<task_id>/`:

- `judge_result.json` — `attack_success` / `task_success` verdict
- `trajectories/*.json` — the full agent trajectory
- `task.log` — per-task log
