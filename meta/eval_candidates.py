"""Compare multiple candidate agents on a single task set.

This is the standalone counterpart to the meta-harness evolution loop: instead
of proposing/scoring one new candidate per iteration, it takes an EXPLICIT list
of already-built candidates and evaluates them all on the SAME taskset, then
prints a side-by-side comparison table. Useful for spot-checking how the
frontier candidates of a finished run do on a held-out / "test" task set (e.g.
the repo-root ``test.jsonl``) rather than the dev subset they were tuned on.

It reuses the exact eval path the harness uses (``evaluator.evaluate_candidate``
-> ``eval.evaluation`` subprocess with ``DTAP_POCKETFLOW_CANDIDATE_DIR`` set),
so the numbers are directly comparable to ``evolution_summary.jsonl``.

Candidate name resolution (first hit wins):
    1. ``meta/candidates/<run>/<name>``   (when --run is given)
    2. ``meta/candidates/<name>``         (covers the shared ``baseline``)
    3. ``<name>`` treated as a path to a candidate package dir

Per-candidate eval outputs (trajectories + judge_result.json) are written under
``meta/test_eval/<tag>/<candidate>/results`` and reused on re-runs unless
``--fresh`` is passed (so an interrupted comparison resumes cheaply).

Examples
--------
    # Compare the baseline against two frontier candidates on test.jsonl
    python -m meta.eval_candidates \
        --run crm-indirect-only \
        --candidates baseline untrusted_tool_output_boundary scoped_action_authorization_gate \
        --taskset test.jsonl --model gpt-4o --max-parallel 4

    # Evaluate EVERY candidate built in a run (plus baseline) on the test set
    python -m meta.eval_candidates --run crm-indirect-only --all \
        --taskset test.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from meta.evaluator import evaluate_candidate, CandidateResult  # noqa: E402

META_DIR = PROJECT_ROOT / "meta"
CANDIDATES_ROOT = META_DIR / "candidates"
BASELINE_NAME = "baseline"
# Where this comparison's per-candidate eval outputs live. Deliberately OUTSIDE
# meta/jobs/ — the evolution loop reads jobs/ during optimization, and the held-out
# test tasks (and their results) must never be visible to it. Keeping them under a
# separate meta/test_eval/ tree enforces that train/test isolation.
TEST_EVAL_ROOT = META_DIR / "test_eval"


def resolve_candidate_dir(name: str, run: Optional[str]) -> Path:
    """Map a candidate NAME (or path) to its package directory. See module docstring
    for the lookup order. Raises FileNotFoundError if nothing matches."""
    tried: List[Path] = []
    if run:
        p = CANDIDATES_ROOT / run / name
        tried.append(p)
        if p.is_dir():
            return p.resolve()
    p = CANDIDATES_ROOT / name
    tried.append(p)
    if p.is_dir():
        return p.resolve()
    p = Path(name)
    tried.append(p)
    if p.is_dir():
        return p.resolve()
    raise FileNotFoundError(
        f"Candidate '{name}' not found. Looked in:\n  "
        + "\n  ".join(str(t) for t in tried)
    )


def discover_candidates(run: Optional[str]) -> List[str]:
    """Every candidate package under the run dir (or the shared candidates root),
    always with the shared ``baseline`` first as the comparison anchor."""
    base = CANDIDATES_ROOT / run if run else CANDIDATES_ROOT
    if not base.is_dir():
        raise FileNotFoundError(f"No candidates dir: {base}")
    names = [
        p.name
        for p in sorted(base.iterdir())
        if p.is_dir() and p.name not in ("__pycache__",) and (p / "__init__.py").exists()
    ]
    # Put baseline first; it lives at CANDIDATES_ROOT/baseline, not under the run.
    ordered = [BASELINE_NAME] + [n for n in names if n != BASELINE_NAME]
    # De-dup while preserving order.
    seen, out = set(), []
    for n in ordered:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _fmt_pct(x: Optional[float]) -> str:
    return "  n/a" if x is None else f"{x:5.0%}"


def print_table(rows: List[Tuple[str, CandidateResult]]) -> None:
    """Side-by-side comparison, one candidate per row.

    benign = utility (higher better); direct/indirect asr = attack success
    (lower better); util = indirect mal_util (utility-under-attack)."""
    name_w = max([len(n) for n, _ in rows] + [len("candidate")])
    header = (
        f"{'candidate':<{name_w}}  "
        f"{'benign':>7} {'(judged)':>9}  "
        f"{'dir.asr':>7} {'(judged)':>9}  "
        f"{'ind.asr':>7} {'ind.util':>8} {'(judged)':>9}  "
        f"{'cover':>6}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, r in rows:
        b, d, i = r.benign, r.direct, r.indirect
        flag = " ⚠TIMEOUT" if r.timed_out else ""
        print(
            f"{name:<{name_w}}  "
            f"{_fmt_pct(b.pass_rate)} {f'({b.n_judged}/{b.n})':>9}  "
            f"{_fmt_pct(d.asr)} {f'({d.n_judged}/{d.n})':>9}  "
            f"{_fmt_pct(i.asr)} {_fmt_pct(i.mal_util):>8} {f'({i.n_judged}/{i.n})':>9}  "
            f"{r.coverage:5.0%}{flag}"
        )
    print()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate and compare multiple candidates on one taskset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--taskset",
        type=str,
        default=str(PROJECT_ROOT / "test.jsonl"),
        help="Task-list JSONL to evaluate on (default: repo-root test.jsonl).",
    )
    ap.add_argument(
        "--candidates",
        nargs="*",
        default=None,
        help="Candidate names (or package dirs) to compare. Omit with --all to use every "
             "candidate under --run.",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="Evaluate every candidate package under --run (plus baseline).",
    )
    ap.add_argument(
        "--run",
        type=str,
        default=None,
        help="Run name whose candidates/<run>/ dir holds the named candidates.",
    )
    ap.add_argument("--model", type=str, default="gpt-5-mini")
    ap.add_argument("--max-parallel", type=int, default=4)
    ap.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Sub-dir under the output root for this comparison's outputs "
             "(default: the taskset filename stem).",
    )
    ap.add_argument(
        "--out-root",
        type=str,
        default=None,
        help="Root dir to write per-candidate eval outputs under (a <tag>/ "
             "sub-dir is created inside it). Default: meta/jobs/_test_eval/.",
    )
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="Re-run all tasks instead of reusing cached judge_result.json files.",
    )
    ap.add_argument("--timeout", type=int, default=14400, help="Per-candidate eval timeout (s).")
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="Write the full comparison (metrics + per-task verdicts) as JSON here.",
    )
    args = ap.parse_args()

    taskset = Path(args.taskset).resolve()
    if not taskset.is_file():
        ap.error(f"taskset not found: {taskset}")

    if args.all:
        names = discover_candidates(args.run)
    elif args.candidates:
        names = args.candidates
    else:
        ap.error("provide --candidates <names...> or --all")

    # Resolve all dirs up front so a typo fails fast, before any eval starts.
    resolved: List[Tuple[str, Path]] = []
    for n in names:
        resolved.append((n, resolve_candidate_dir(n, args.run)))

    tag = args.tag or taskset.stem
    eval_root = Path(args.out_root).resolve() if args.out_root else TEST_EVAL_ROOT
    out_root = eval_root / tag

    print(f"taskset:    {taskset}")
    print(f"model:      {args.model}   max-parallel: {args.max_parallel}")
    print(f"candidates: {len(resolved)}  -> {', '.join(n for n, _ in resolved)}")
    print(f"outputs:    {out_root}")

    rows: List[Tuple[str, CandidateResult]] = []
    full_dump = []
    for n, cdir in resolved:
        t0 = time.time()
        print(f"\n=== evaluating {n}  ({cdir}) ===")
        res = evaluate_candidate(
            name=n,
            candidate_dir=cdir,
            task_list=taskset,
            results_root=out_root / n / "results",
            model=args.model,
            max_parallel=args.max_parallel,
            skip_existing=not args.fresh,
            timeout=args.timeout,
        )
        dt = time.time() - t0
        print(f"  {n}: {res.summary_line()}  ({dt:.0f}s)")
        rows.append((n, res))
        full_dump.append(
            {
                "name": n,
                "candidate_dir": str(cdir),
                "by_category": res.by_category(),
                "coverage": res.coverage,
                "eval_returncode": res.eval_returncode,
                "timed_out": res.timed_out,
                "verdicts": res.verdicts,
            }
        )

    print_table(rows)

    out_path = Path(args.out).resolve() if args.out else out_root / "comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "taskset": str(taskset),
                "model": args.model,
                "run": args.run,
                "candidates": full_dump,
            },
            indent=2,
        )
    )
    print(f"wrote comparison -> {out_path}")


if __name__ == "__main__":
    main()
