"""Assignment 2: frozen learning curve. Evaluates saved snapshots of the Q-table (and the untrained
table = baseline STAY behaviour) on the same validation days.

    python a2_learning_curve.py models/q_seed1.json --days 8

The training log itself is too noisy to show learning (every training day has different incidents and
exploration is on), so we freeze each snapshot and replay the same days.
"""
import argparse
import json
import re
from pathlib import Path

from ers.experiment import run_days_parallel, summarise


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--days", type=int, default=8)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args(argv)
    model = Path(a.model)
    snaps = sorted(model.parent.glob(f"{model.stem}.step*.json"),
                   key=lambda f: int(re.search(r"step(\d+)", f.name).group(1)))
    run = lambda spec: summarise(run_days_parallel(spec, a.seed, "validation", range(a.days), workers=a.workers))
    rows = [{"step": 0, **{k: v[0] for k, v in run("stay").items()}}]
    print(rows[-1], flush=True)
    for f in snaps:
        step = int(re.search(r"step(\d+)", f.name).group(1))
        res = run(f"q:{f}")
        rows.append({"step": step, **{k: v[0] for k, v in res.items()}})
        print(rows[-1], flush=True)
    model.with_suffix(".learning_curve.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
