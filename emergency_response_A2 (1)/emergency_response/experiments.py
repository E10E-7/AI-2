"""Ablation experiments: does each AI component actually help?

Every variant produces a plan; every plan is then evaluated in the SAME way:
  * planned statistics (expected times under the full belief model)
  * Monte Carlo replay in worlds sampled from the full belief model (same seed for all variants)

    python experiments.py [scenario_folder] [--mc-runs N]
"""
from __future__ import annotations

import argparse

from ers.data import load_scenario
from ers.dispatcher import Dispatcher
from ers.evaluation import compute_stats, monte_carlo
from ers.roads import RoadConditionModel
from ers.search import Router
from ers.validate import validate_plan


def plan_with(sc, planning_model, node_limit=200_000, naive=False):
    if naive:   # ignores reports and traffic: free-flow times, no road ever excluded
        cost = lambda u, v: sc.graph.roads[(u, v)].base_time
        router, time_fn = Router(sc.graph, cost), cost
    else:
        router, time_fn = Router(sc.graph, planning_model.cost), planning_model.expected_time
    d = Dispatcher(sc, router, time_fn, node_limit=node_limit)
    assignments, unhandled = d.run()
    return assignments, unhandled


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scenario", nargs="?", default="scenarios/scenario3")
    p.add_argument("--mc-runs", type=int, default=2000)
    a = p.parse_args()
    sc = load_scenario(a.scenario)
    truth = RoadConditionModel(sc)            # the belief model used to sample 'true' worlds

    variants = {
        "full (CSP B&B, thr=0.5, risk=1)": dict(model=truth),
        "greedy allocation":               dict(model=truth, node_limit=0),
        "naive routing (ignore Bayes/HMM)": dict(model=truth, naive=True),
        "no risk penalty (risk=0)":        dict(model=RoadConditionModel(sc, risk_weight=0.0)),
        "risk=3":                          dict(model=RoadConditionModel(sc, risk_weight=3.0)),
        "block threshold 0.3":             dict(model=RoadConditionModel(sc, block_threshold=0.3)),
        "block threshold 0.8":             dict(model=RoadConditionModel(sc, block_threshold=0.8)),
    }
    print(f"{'variant':34} {'valid':>5} {'handled':>7} {'plan avg resp':>13} {'plan DL%':>8} "
          f"{'MC DL%':>7} {'MC p5':>6} {'MC all-pass%':>12}")
    for name, cfg in variants.items():
        assignments, unhandled = plan_with(sc, cfg["model"], cfg.get("node_limit", 200_000), cfg.get("naive", False))
        plan = [x.to_plan_entry() for x in assignments]
        rep = validate_plan(plan, sc, truth)
        # planned stats re-computed with the TRUE belief model's expected times (validator arrivals)
        for x in assignments:
            x.arrival = rep.arrivals[x.incident_id]
        s = compute_stats(sc, assignments, unhandled)
        mc = monte_carlo(plan, sc, truth, runs=a.mc_runs, seed=42)
        print(f"{name:34} {str(rep.valid):>5} {s['handled']:>7} {s['avg_response']:13.1f} "
              f"{s['deadline_pct']:8.1f} {mc['mean_deadline_pct']:7.1f} {mc['p5_deadline_pct']:6.1f} "
              f"{mc['all_passable_pct']:12.1f}")
    print(f"\nSingle-dispatch-from-base reference (bound only for t=0 incidents): {feasibility_bound(sc, truth):.1f}% deadlines")
    sensitivity(sc, a.mc_runs)


def feasibility_bound(sc, model):
    """Reference value (NOT an upper bound in general): incidents a capable responder could reach in
    time if it left its START location for that incident alone, at max(timestamp, availability).
    It is a true bound only for incidents at t=0; later incidents can be reached faster in the real
    plan because responders reposition (they are already nearby after an earlier incident)."""
    router = Router(sc.graph, model.cost)
    ok = 0
    for i in sc.incidents:
        best = float("inf")
        for r in sc.responders:
            if i.capability not in r.capabilities:
                continue
            path, _ = router.route(r.location, i.location)
            if path:
                travel = sum(model.expected_time(u, v) for u, v in zip(path, path[1:]))
                best = min(best, max(i.timestamp, r.available_at) + travel)
        ok += best <= i.deadline + 1e-9
    return 100.0 * ok / len(sc.incidents)


def sensitivity(sc, mc_runs):
    """How much do results depend on our (unprescribed) traffic multipliers?
    Each row plans AND evaluates with the same multipliers."""
    print(f"\n{'traffic multipliers L/M/H':34} {'ref DL%':>9} {'plan DL%':>8} {'MC DL%':>7}")
    for mult in [(1.0, 1.0, 1.0), (1.0, 1.1, 1.25), (1.0, 1.2, 1.5), (1.0, 1.5, 2.0)]:
        m = RoadConditionModel(sc, traffic_mult=dict(zip(["Low", "Medium", "High"], mult)))
        assignments, unhandled = plan_with(sc, m)
        s = compute_stats(sc, assignments, unhandled)
        mc = monte_carlo([x.to_plan_entry() for x in assignments], sc, m, runs=mc_runs, seed=42)
        tag = "  <- default" if mult == (1.0, 1.2, 1.5) else ""
        print(f"{str(mult) + tag:34} {feasibility_bound(sc, m):9.1f} {s['deadline_pct']:8.1f} "
              f"{mc['mean_deadline_pct']:7.1f}")


if __name__ == "__main__":
    main()
