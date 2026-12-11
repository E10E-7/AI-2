"""Assignment 2: compare repositioning policies on the SAME generated days (frozen evaluation).

    python a2_evaluate.py --seed 73 --split evaluation --days 16 \
        --policies stay station hot random q:models/qtable.json --out results/evaluation

Every policy uses the same city, roster, road beliefs, planner (CSP) settings and days, so the only
difference is where idle responders wait. A Q-table is loaded FROZEN (epsilon = 0, no updates).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ers.experiment import paired_difference, run_days_parallel, summarise
from ers.policies import HOT, STATION, STAY, FixedPolicy, RandomPolicy
from ers.qlearning import QLearner


def make_policy(spec: str):
    if spec == "stay":
        return FixedPolicy(STAY)
    if spec == "station":
        return FixedPolicy(STATION)
    if spec == "hot":
        return FixedPolicy(HOT)
    if spec == "random":
        return RandomPolicy(seed=0)
    if spec.startswith("q:"):
        agent = QLearner.load(spec[2:])     # frozen
        agent.name = "q:" + Path(spec[2:]).stem
        return agent
    raise ValueError(spec)


def table(results, baseline="stay") -> str:
    lines = [f"{'policy':<22}{'deadlines %':>14}{'critical %':>14}{'avg resp (s)':>16}{'unhandled':>11}"
             f"{'overtime (h)':>14}{'reposition (h)':>16}{'  vs ' + baseline + ' (paired, deadlines %)'}"]
    base = results.get(baseline)
    for name, rows in results.items():
        s = summarise(rows)
        cmp = ""
        if base and name != baseline:
            d = paired_difference(base, rows)
            c = paired_difference(base, rows, "critical_pct")
            cmp = (f"  {d['mean']:+.2f} ± {d['se']:.2f} (better {d['better']}/{d['n']} days); "
                   f"critical {c['mean']:+.2f} ± {c['se']:.2f}")
        lines.append(f"{name:<22}{s['deadline_pct'][0]:>8.2f} ±{s['deadline_pct'][1]:>4.1f}"
                     f"{s['critical_pct'][0]:>8.2f} ±{s['critical_pct'][1]:>4.1f}"
                     f"{s['avg_response'][0]:>10.0f} ±{s['avg_response'][1]:>4.0f}"
                     f"{s['unhandled'][0]:>11.1f}{s['overtime_s'][0] / 3600:>14.1f}"
                     f"{s['reposition_drive_s'][0] / 3600:>16.1f}{cmp}")
    lines.append("(mean ± sd over days; paired: mean per-day difference ± standard error)")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--split", default="evaluation", choices=("training", "validation", "evaluation"))
    p.add_argument("--days", type=int, default=16)
    p.add_argument("--first-day", type=int, default=0)
    p.add_argument("--policies", nargs="+", default=["stay", "station", "hot"])
    p.add_argument("--demand-scale", type=float, default=1.0,
                   help="generator demand scale (1.0 = the tested workload); used for the load experiment")
    p.add_argument("--out", default="results/evaluation")
    p.add_argument("--workers", type=int, default=1,
                   help="processes; days are independent for a frozen policy, results are identical")
    a = p.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    days = list(range(a.first_day, a.first_day + a.days))
    results = {}
    for spec in a.policies:
        name = getattr(make_policy(spec), "name", spec)
        results[name] = run_days_parallel(spec, a.seed, a.split, days, a.demand_scale, a.workers)
        (out / f"{name.replace(':', '_')}.json").write_text(json.dumps(results[name], indent=1))
        print(f"done {name}: {summarise(results[name])['deadline_pct'][0]:.2f}% deadlines met", flush=True)
    text = (f"seed={a.seed} split={a.split} days={days[0]}..{days[-1]} demand_scale={a.demand_scale}\n"
            + table(results))
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
