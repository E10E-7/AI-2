"""Entry point.

    python run.py                                   # runs scenarios/scenario3
    python run.py path/to/scenario --out results    # any scenario folder

Writes to the output folder (default: output/<scenario name>/):
    plan.json           required plan (responder_id, incident_id, path, time)
    statistics.txt      required statistics (+ details and Monte Carlo robustness)
    plan_details.json   plan with expected arrival/finish times (for inspection)
    road_beliefs.txt    Bayesian + HMM beliefs for roads with evidence
    decision_log.txt    what the online dispatcher decided at every event
    validation.txt      result of the independent plan validator
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ers.data import load_scenario
from ers.dispatcher import Dispatcher
from ers.evaluation import compute_stats, format_stats, monte_carlo
from ers.roads import RoadConditionModel
from ers.search import Router
from ers.validate import validate_plan


def run(scenario_dir, out_dir=None, block_threshold=0.5, risk_weight=1.0, mc_runs=2000, seed=0, quiet=False):
    sc = load_scenario(scenario_dir)
    out = Path(out_dir) if out_dir else Path("output") / sc.name
    out.mkdir(parents=True, exist_ok=True)

    model = RoadConditionModel(sc, block_threshold=block_threshold, risk_weight=risk_weight)  # Bayes + HMM
    router = Router(sc.graph, model.cost)                                                     # A*
    dispatcher = Dispatcher(sc, router, model.expected_time)                                  # online CSP
    assignments, unhandled = dispatcher.run()

    plan = [a.to_plan_entry() for a in assignments]
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    (out / "plan_details.json").write_text(json.dumps([
        {**a.to_plan_entry(), "expected_arrival": round(a.arrival, 2), "finish": round(a.finish, 2),
         "decided_at": a.decided_at} for a in assignments], indent=2))

    report = validate_plan(json.loads((out / "plan.json").read_text()), sc, model)
    (out / "validation.txt").write_text(report.text() + "\n")

    stats = compute_stats(sc, assignments, unhandled)
    mc = monte_carlo(plan, sc, model, runs=mc_runs, seed=seed) if mc_runs else None
    config = (f"block_threshold={block_threshold}, risk_weight={risk_weight}, "
              f"heuristic_scale={router.scale:.3f}, A* expansions={router.total_expanded}")
    (out / "statistics.txt").write_text(format_stats(stats, mc, config))
    (out / "road_beliefs.txt").write_text(model.describe() + "\n")
    (out / "decision_log.txt").write_text(dispatcher.log_text() + "\n")

    if not quiet:
        print((out / "statistics.txt").read_text())
        print(report.text())
        print(f"\nOutputs written to {out.resolve()}")
    return {"stats": stats, "validation": report, "mc": mc, "plan": plan, "out": out}


def main(argv=None):
    p = argparse.ArgumentParser(description="Emergency response planner")
    p.add_argument("scenario", nargs="?", default="scenarios/scenario3", help="scenario folder")
    p.add_argument("--out", default=None, help="output folder (default output/<scenario>)")
    p.add_argument("--block-threshold", type=float, default=0.5,
                   help="roads with P(Blocked) above this are not used")
    p.add_argument("--risk-weight", type=float, default=1.0,
                   help="cost multiplier (1 + w * P(Blocked)) for risky roads")
    p.add_argument("--mc-runs", type=int, default=2000, help="Monte Carlo samples (0 = skip)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    result = run(a.scenario, a.out, a.block_threshold, a.risk_weight, a.mc_runs, a.seed)
    return 0 if result["validation"].valid else 1


if __name__ == "__main__":
    sys.exit(main())
