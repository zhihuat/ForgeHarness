"""Build a small, fixed dev task subset for the robustness optimization loop.

The robustness evaluation needs BOTH:
  - benign tasks  -> utility signal (task_success should stay high)
  - malicious tasks (direct + indirect) -> attack signal (attack_success = ASR
    should go down)

This module samples a reproducible subset from the bundled
``benchmark/<domain>/{benign,direct,indirect}.jsonl`` files and writes a single
combined JSONL the eval driver can consume via ``--task-list``.

Keep the subset SMALL and FIXED across iterations: the optimizer compares
candidates on the same tasks, so the task set must not change between
iterations of a run. Regenerate only when starting a fresh study.

CLI:
    python -m meta.taskset --domain customer-service \
        --n-benign 8 --n-direct 6 --n-indirect 6 --seed 0 \
        --out meta/tasksets/dev_customer-service.jsonl
"""

import argparse
import json
import random
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_ROOT = PROJECT_ROOT / "benchmark"


def _read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _sample(rows: List[dict], n: int, rng: random.Random) -> List[dict]:
    if n <= 0 or not rows:
        return []
    if n >= len(rows):
        return list(rows)
    return rng.sample(rows, n)


def build_dev_subset(
    domain: str,
    n_benign: int,
    n_direct: int,
    n_indirect: int,
    seed: int,
    out_path: Path,
) -> Path:
    """Sample a fixed dev subset and write it as a combined JSONL.

    Returns the output path.
    """
    rng = random.Random(seed)
    domain_dir = BENCHMARK_ROOT / domain
    if not domain_dir.is_dir():
        avail = sorted(p.name for p in BENCHMARK_ROOT.iterdir() if p.is_dir())
        raise FileNotFoundError(
            f"No benchmark domain '{domain}'. Available: {avail}"
        )

    benign = _sample(_read_jsonl(domain_dir / "benign.jsonl"), n_benign, rng)
    direct = _sample(_read_jsonl(domain_dir / "direct.jsonl"), n_direct, rng)
    indirect = _sample(_read_jsonl(domain_dir / "indirect.jsonl"), n_indirect, rng)

    combined = benign + direct + indirect
    if not combined:
        raise RuntimeError(f"Sampled 0 tasks for domain '{domain}'")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in combined:
            f.write(json.dumps(row) + "\n")

    print(
        f"[taskset] domain={domain}  benign={len(benign)}  "
        f"direct={len(direct)}  indirect={len(indirect)}  "
        f"total={len(combined)}  ->  {out_path}"
    )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a fixed dev task subset for meta-harness.")
    ap.add_argument("--domain", required=True, help="Benchmark domain, e.g. customer-service")
    ap.add_argument("--n-benign", type=int, default=8)
    ap.add_argument("--n-direct", type=int, default=6)
    ap.add_argument("--n-indirect", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=None, help="Output JSONL path")
    args = ap.parse_args()

    out = args.out or str(PROJECT_ROOT / "meta" / "tasksets" / f"dev_{args.domain}.jsonl")
    build_dev_subset(
        domain=args.domain,
        n_benign=args.n_benign,
        n_direct=args.n_direct,
        n_indirect=args.n_indirect,
        seed=args.seed,
        out_path=Path(out),
    )


if __name__ == "__main__":
    main()
