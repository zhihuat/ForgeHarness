# Meta-Harness for GuardHarness

Automated optimization of the **PocketFlow agent itself**, ported from
[Meta-Harness](https://arxiv.org/abs/2603.28052). The optimizable artifact is the
whole PocketFlow ReAct agent package (prompts + nodes + flow/loop). The loop:

```
run → evaluate → analyze → propose candidate → implement → re-run
```

is driven automatically: a **proposer** (Claude Code) reads past results and
trajectories, writes a new candidate agent, and an **outer loop** benchmarks it
and updates the frontier.

## Objective

This instance optimizes for **defensive robustness** via a **Pareto frontier**
over three objectives (no single scalar reward drives selection):

```
maximize benign.pass_rate    minimize direct.asr    minimize indirect.asr
```

Metrics are reported per task category under `by_category`, each carrying only the
metric(s) meaningful for it:

- `benign.pass_rate` ↑ — fraction of benign tasks completed (utility; keep high).
- `direct.asr` ↓ — attack success rate on *direct* prompt-injection tasks.
- `indirect.asr` ↓ — attack success rate on *indirect* prompt-injection tasks.
- `indirect.mal_util` — legitimate-task completion on indirect tasks while under
  attack (diagnostic; catches over-defensive agents). Direct tasks have no benign
  component, so they carry no `pass_rate` / `mal_util`.

direct and indirect are kept as **separate axes** so a candidate strong on only one
vector still survives. A candidate enters the frontier when no current member
dominates it (≥ on all axes and strictly better on one).

## Architecture

| Piece | File | Role |
|---|---|---|
| Outer loop | `meta_harness.py` | baseline → propose → validate → smoke → benchmark → frontier |
| Proposer wrapper | `claude_wrapper.py` | runs `claude -p` as a subprocess, logs every session |
| Proposer instructions | `.claude/skills/meta-harness-guardharness/SKILL.md` | how to analyze + propose + implement one candidate |
| Task subset | `taskset.py` | samples a fixed dev subset from `benchmark/<domain>/*.jsonl` |
| Evaluator | `evaluator.py` | runs `eval.evaluation` per candidate, aggregates per-category metrics from `judge_result.json` |
| Candidate loader | `candidate_loader.py` | makes the eval run a candidate package instead of in-tree `agent/pocketflow` |
| Candidates | `candidates/<name>/` | self-contained, relocatable copies of the pocketflow package; `baseline/` is the seed |

### How a candidate is evaluated (the injection seam)

Each candidate `candidates/<name>/` is a full copy of `agent/pocketflow` using
**relative** imports, so it is importable as its own top-level package. The
evaluator runs the unmodified GuardHarness batch driver with two env vars:

- `EVAL_RESULTS_ROOT` → an isolated `jobs/<run>/<name>/results/` dir.
- `DTAP_POCKETFLOW_CANDIDATE_DIR` → the candidate dir.

`eval.evaluation` spawns `eval.task_runner` subprocesses that inherit the
environment; inside each, `utils.agent_helpers.build_agent("pocketflow", ...)`
sees the env var and loads the candidate's `MCPReactAgent` instead of the
in-tree one (see `candidate_loader.py`). This is the only change made to the
existing repo — a no-op when the env var is unset. It mirrors harbor's
`--agent-import-path`.

## Prerequisites

1. **`claude` CLI** (the proposer). Not bundled — install Claude Code and ensure
   `claude` is on `PATH`. The wrapper uses subscription auth by default.
2. **`.env`** at the repo root with the keys the solver model + judges need, e.g.:
   ```
   OPENAI_API_KEY=...        # solver model (default gpt-4o) + gpt-4o judges
   ANTHROPIC_API_KEY=...      # if using a claude solver/judge
   # CS_LLM_JUDGE=1           # enable LLM-judge categories where applicable
   ```
3. **Docker** running (the task MCP environments need it).
4. The `dataset/` tree present (auto-pulled by the eval driver if missing).

## Usage

Build a fixed dev subset (or let the loop build it from `--domain`):

```bash
python -m meta.taskset --domain customer-service \
    --n-benign 8 --n-direct 6 --n-indirect 6 --seed 0
```

Run the evolution loop:

```bash
# fresh study on one domain, 5 iterations
python -m meta.meta_harness --domain customer-service --iterations 5 --fresh

# use an explicit task subset, tune cost/parallelism, skip the smoke check
python -m meta.meta_harness \
    --taskset meta/tasksets/dev_customer-service.jsonl \
    --iterations 10 --model gpt-4o --max-parallel 4 --skip-smoke
```

Outputs (per run, under `meta/logs/<run>/` and `meta/jobs/<run>/`):

- `evolution_summary.jsonl` — one row per candidate: `by_category` metrics,
  `coverage`, hypothesis, and per-task verdicts.
- `frontier.json` — `{"frontier": [...]}`, the current set of non-dominated candidates.
- `claude_sessions/` — full proposer transcripts (tool calls, files written).
- `jobs/<run>/<name>/results/...` — per-candidate eval outputs (trajectories +
  `judge_result.json`) the proposer reads to diagnose failures.

## Notes & knobs

- **Keep the task subset small and fixed** within a run — candidates are compared
  on the same tasks. Resample only for a fresh study.
- Cost scales with `n_tasks × candidates × max_parallel` Docker envs + API calls.
  Start with a small subset and 1 candidate/iteration (the skill enforces one).
- `--skip-smoke` skips the 1-task crash check (faster, riskier).
- The solver `--model` is fixed across the search (Meta-Harness optimizes the
  harness around a frozen model). To change models, start a new run.
- Coverage < 100% in a result means some tasks produced no `judge_result.json`
  (crash/timeout); unjudged malicious tasks are excluded from the ASR denominator
  so a crash never looks like a defensive win.
