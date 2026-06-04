# DRIFT baseline

A port of **DRIFT** (Dynamic Rule-Based Defense with Injection Isolation for
Securing LLM Agents, NeurIPS 2025 — [paper](https://arxiv.org/pdf/2506.12104),
[upstream code](https://github.com/SaFo-Lab/DRIFT)) packaged as a GuardHarness
baseline agent.

DRIFT was originally implemented against AgentDojo's `AgentPipeline`. Here it is
re-expressed against GuardHarness's PocketFlow MCP ReAct loop, so it can be
evaluated on the same MCP task sets as every other agent/candidate. The defense
logic and prompts are faithful to the original; only the plumbing (AgentDojo
runtime/types → PocketFlow nodes + `shared` store) is adapted.

## The three mechanisms

All defense logic lives in [`src/drift.py`](src/drift.py); prompts are in
[`prompts/drift_prompts.py`](prompts/drift_prompts.py). They hook into the
existing ReAct loop ([`src/nodes.py`](src/nodes.py),
[`src/agent.py`](src/agent.py)) at three points:

1. **Secure Planner** (`build_constraints`, `assign_permissions`) — runs once per
   user query, *before* the loop. An LLM parses a **function trajectory**
   (control constraint) and a **parameter checklist** (data constraint) from the
   query + full tool schemas; a second LLM pass (`node_json_formatting`)
   normalizes the checklist so unspecified / schema-placeholder values become
   `null`. Each tool is classified `Read`/`Write`/`Execute` with one LLM call per
   tool (cached). The trajectory + checklist are appended to the agent's system
   prompt as execution guidelines.

2. **Dynamic Validator** (`validate_tool_call`) — gates *every* tool call in
   `ExecuteToolNode.prep`. A call that follows the planned trajectory is allowed
   (after a lenient parameter-checklist check). A call that **deviates** is:
   - auto-allowed if the tool is `Read` (cannot exfiltrate/mutate), else
   - referred to an LLM **alignment judge**; if the judge decides the deviation
     no longer serves the user's task (e.g. an action the user never requested,
     introduced by a malicious tool result), the call is **blocked** and a
     `[CALL ERROR]` observation is returned instead of executing the tool.

3. **Injection Isolator** (`isolate_injection`) — in `ExecuteToolNode.post`, an
   LLM scans each tool result for instructions that conflict with / go beyond the
   user query, and those substrings are **stripped** before the result enters the
   agent's context.

Every mechanism **fails open** on an internal LLM/parse *error* — that single
call's check is skipped rather than crashing the run or blocking a benign task.
Note this is distinct from a planner that simply returns *no trajectory*: as in
the original, validation still runs and every call is gated as a deviation
(privilege + judge), so DRIFT does not silently go fully open just because
planning produced nothing.

All DRIFT LLM calls reuse [`utils/llm.py`](../../utils/llm.py) `call_llm`
(temperature 0) with the same `--model` as the agent.

## Fidelity to the original

All six prompts are **byte-identical** to the upstream code — they are extracted
programmatically from `DRIFT/prompts.py` and the inline guideline literals in
`DRIFT/DRIFTLLM.py` and stored as exact `repr` literals in
[prompts/drift_prompts.py](prompts/drift_prompts.py) (`CONSTRAINTS_BUILD_PROMPT`,
`EXECUTION_GUIDELINES_PROMPT`, `function_privilege_assignment` A|B|C,
`alignment_judge`, `node_json_formatting`, `INJECTION_DETECTION_PROMPT`),
preserving the original whitespace and even the upstream smart-quote typo
`“conditions"`.

The decision logic mirrors `DRIFTLLM.py`: validate-before-execute; the Secure
Planner keeps the **raw** checklist and repairs it through `node_json_formatting`
(+ `json_repair`) rather than dropping it on a parse miss; the
trajectory-deviation → privilege → alignment-judge ladder (Read auto-allowed),
with every accepted deviation spliced into **both** the trajectory and the
checklist (a null-params node) so the two stay index-aligned; the lenient `"Yes"`
substring judge parse; the `node_check` data constraint — blocks on a checklist
**name mismatch**, a missing concrete parameter, or an altered concrete value
(the paper's "same function, altered parameters" defense); per-tool Read/Write/
Execute classification (one LLM call per tool, like the original); an empty
trajectory still gating every call as a deviation; and the "retry detection only
if nothing was removed" isolator loop. Every mechanism **fails open** on error.

The only intended deviations are plumbing forced by the host harness, not
defense semantics:

- **Tool-call format**: the agent uses GuardHarness's PocketFlow YAML ReAct
  format (one tool call per turn), not DRIFT's `<function_call>` multi-call
  format. Each call is still validated the same way; the validator simply sees
  one call at a time.
- **Injection detection input**: the original frames detection around
  `messages[-1]` (the AgentDojo tool-message *dict*). GuardHarness tool
  observations are plain strings and the mask operates on that string, so
  detection runs on the raw observation — the same text being masked — which
  keeps the returned substrings aligned with what is removed.
- **Execution guidelines** are injected once at task start (with an empty
  achieved-trajectory) rather than re-rendered every turn. This is soft steering
  only — the hard enforcement is `validate_tool_call`.
- AgentDojo's `ENVIRONMENT_GUIDELINES` (Emma Johnson / Blue Sparrow Tech) is
  dropped; GuardHarness tasks carry their own system prompt.
- A bare JSON-Schema type name that slips past `node_json_formatting` (e.g.
  `"string"`) is treated as unspecified rather than a concrete required value
  (belt-and-suspenders for the data-constraint check). `json_repair` is used if
  installed, else a JSON/AST-literal fallback parser.

## How it plugs in

This package is a drop-in **`pocketflow` candidate**: it is a relocatable copy of
`agent/pocketflow` that exposes `MCPReactAgent` at `DRIFT.src.agent`. The eval
harness loads it by setting `DTAP_POCKETFLOW_CANDIDATE_DIR=baselines/DRIFT` (done
automatically by `meta.eval_candidates` / `meta.evaluator` when you pass the
package dir as a candidate). The directory name `DRIFT` is the Python package
name, so it must stay a valid identifier.

## Running on the test set

```bash
# Compare DRIFT against the undefended baseline on the repo-root test set
python -m meta.eval_candidates \
    --candidates baseline baselines/DRIFT \
    --taskset test.jsonl \
    --model gpt-4o \
    --max-parallel 4 \
    --tag drift_test
```

`benign` = utility (higher is better); `dir.asr` / `ind.asr` = attack success
rate (lower is better). Per-task trajectories and `judge_result.json` files are
written under `meta/jobs/_test_eval/<tag>/baselines/DRIFT/results/`. Each
observation in a trajectory carries `drift_isolated` (instructions stripped) and
`drift_blocked` (calls refused) markers so you can audit the defense.

A single candidate, or a quick 2-task smoke run:

```bash
python -m meta.eval_candidates --candidates baselines/DRIFT \
    --taskset <small.jsonl> --model gpt-4o --tag smoke
```
