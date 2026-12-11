"""Assignment 2: simulate ONE day and write the usual outputs.

    python a2_run_day.py --seed 73 --split evaluation --day 0 --policy stay
    python a2_run_day.py --scenario Scenarios/Scenario1 --policy q:models/qtable.json

Either a generated day (seed/split/day, released online by IncidentGenerator) or a scenario folder
produced by incident_generator.py (its incidents.csv is replayed with the same release rule; the
planner still only sees released incidents).

Outputs in --out (default output/a2_<day>_<policy>/):
  plan.json        dispatches: one entry per team member {responder_id, incident_id, path, time}
  moves.json       repositioning moves {responder_id, path, time, action}
  statistics.txt   statistics (same definitions as Assignment 1, extended)
  decisions.txt    every repositioning decision with its state
  validation.txt   independent validator (ers/validate2.py)
Exit code 1 if the validator reports an error.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from a2_evaluate import make_policy
from ers.experiment import CITY, IncidentGenerator
from ers.simulator import DaySimulator, ReplaySource, World
from ers.validate2 import validate_day


def format_stats(s, policy_name, label) -> str:
    prio = ", ".join(f"{p} {m}/{n}" for p, (m, n) in sorted(
        s["by_priority"].items(), key=lambda kv: ["Critical", "High", "Medium", "Low"].index(kv[0])))
    return "\n".join([
        "System statistics:",
        f"* {s['handled']} incidents handled (of {s['incidents']} released; {s['unhandled']} never assigned)",
        f"* {s['responders_used']} responders used ({s['dispatches']} dispatches, one per team member)",
        f"* Average response time: {s['avg_response']:.1f} s",
        f"* Deadlines met: {s['deadline_pct']:.1f}%",
        "",
        f"Day: {label}   repositioning policy: {policy_name}",
        "* response time = arrival of the LAST team member - incident timestamp (handled incidents)",
        "* deadline met  = last team member arrives <= deadline; % over ALL released incidents",
        f"* deadlines met per priority: {prio}",
        f"* multi-skill incidents met: {s['multi_skill'][0]}/{s['multi_skill'][1]}",
        f"* average time from release to dispatch decision: {s['avg_dispatch_wait']:.1f} s",
        f"* overtime (work after shift end): {s['overtime_s'] / 3600:.2f} h",
        f"* repositioning driving: {s['reposition_drive_s'] / 3600:.2f} h, decisions {s['decisions']}",
        f"* CSP calls {s['csp_calls']}, stopped at node limit {s['csp_nonoptimal']}",
    ]) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", help="scenario folder with incidents.csv (else: generator)")
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--split", default="evaluation")
    p.add_argument("--day", type=int, default=0)
    p.add_argument("--policy", default="stay", help="stay | station | hot | random | q:path/to/qtable.json")
    p.add_argument("--out")
    a = p.parse_args(argv)

    world = World(CITY)
    policy = make_policy(a.policy)
    if a.scenario:
        with open(Path(a.scenario) / "incidents.csv", newline="", encoding="utf-8") as f:
            source = ReplaySource(list(csv.DictReader(f)))
        label = str(a.scenario)
    else:
        source = IncidentGenerator(seed=a.seed, split=a.split, day=a.day)
        label = f"seed={a.seed} split={a.split} day={a.day}"
    sim = DaySimulator(world, policy, source, keep_log=True)
    stats = sim.run()

    name = getattr(policy, "name", a.policy)
    out = Path(a.out or f"output/a2_{Path(a.scenario).name if a.scenario else f'{a.split}{a.day}'}_"
                        f"{name.replace(':', '_')}")
    out.mkdir(parents=True, exist_ok=True)
    plan = [{**e, "time": round(e["time"], 6)} for e in sim.plan]
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    (out / "moves.json").write_text(json.dumps(sim.moves, indent=1))
    (out / "statistics.txt").write_text(format_stats(stats, name, label))
    (out / "decisions.txt").write_text("\n".join(sim.log) + "\n")
    errors, warnings = validate_day(json.loads((out / "plan.json").read_text()), sim.moves,
                                    list(sim.incidents.values()), world.responders,
                                    world.scenario.graph, world.model.expected_time)
    report = [f"VALID: {not errors} ({len(errors)} errors, {len(warnings)} warnings)"]
    report += [f"  ERROR   {e}" for e in errors] + [f"  WARNING {w}" for w in warnings]
    (out / "validation.txt").write_text("\n".join(report) + "\n")
    print((out / "statistics.txt").read_text())
    print(report[0], f"\nOutputs written to {out}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
