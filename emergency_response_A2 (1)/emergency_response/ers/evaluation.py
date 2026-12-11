"""Statistics (statistics.txt) and Monte Carlo robustness evaluation.

Definitions (all times in SECONDS):
  * incidents handled     = incidents that received a responder in the plan
  * responders used       = distinct responders appearing in the plan
  * response time         = expected arrival time - incident timestamp
                            (includes waiting for a free responder, not only driving)
  * average response time = mean over HANDLED incidents only (unhandled have no arrival)
  * deadlines met         = handled incidents with expected arrival <= deadline,
                            divided by ALL incidents -> an unhandled incident counts as a miss
"""
from __future__ import annotations

import math
import random
import statistics as st
from collections import defaultdict

from .allocation import PRIORITY_WEIGHT


def compute_stats(scenario, assignments, unhandled) -> dict:
    inc = {i.id: i for i in scenario.incidents}
    rows = []
    for a in assignments:
        i = inc[a.incident_id]
        rows.append({"id": i.id, "priority": i.priority, "response": a.arrival - i.timestamp,
                     "wait": a.start - i.timestamp, "travel": a.arrival - a.start,
                     "met": a.arrival <= i.deadline + 1e-9, "slack": i.deadline - a.arrival})
    n_total = len(scenario.incidents)
    met = sum(r["met"] for r in rows)
    by_prio = defaultdict(lambda: [0, 0])
    for i in scenario.incidents:
        by_prio[i.priority][1] += 1
    for r in rows:
        by_prio[r["priority"]][0] += r["met"]
    return {
        "handled": len(rows), "total": n_total,
        "responders_used": len({a.responder_id for a in assignments}),
        "responders_total": len(scenario.responders),
        "avg_response": st.mean(r["response"] for r in rows) if rows else float("nan"),
        "avg_wait": st.mean(r["wait"] for r in rows) if rows else float("nan"),
        "avg_travel": st.mean(r["travel"] for r in rows) if rows else float("nan"),
        "deadlines_met": met, "deadline_pct": 100.0 * met / n_total if n_total else 100.0,
        "by_priority": dict(by_prio), "rows": rows, "unhandled": unhandled,
    }


def format_stats(s: dict, mc: dict | None = None, config: str = "") -> str:
    out = ["System statistics:",
           f"* {s['handled']} incidents handled",
           f"* {s['responders_used']} responders used",
           f"* Average response time: {s['avg_response']:.1f} s",
           f"* Deadlines met: {s['deadline_pct']:.1f}%",
           "",
           "Details (time unit: seconds):",
           f"* incidents in scenario: {s['total']}, unhandled: {len(s['unhandled'])} "
           f"{[i.id for i in s['unhandled']]}",
           f"* responders used: {s['responders_used']} of {s['responders_total']}",
           f"* average waiting before dispatch: {s['avg_wait']:.1f} s, average travel: {s['avg_travel']:.1f} s",
           "* response time = expected arrival - incident timestamp, averaged over handled incidents",
           "* deadline % = (handled AND arrived <= deadline) / ALL incidents; unhandled count as missed",
           "* deadlines met per priority: " + ", ".join(
               f"{p} {m}/{n}" for p, (m, n) in sorted(s["by_priority"].items(),
                                                      key=lambda kv: -PRIORITY_WEIGHT.get(kv[0], 0))),
           "",
           "Per incident:"]
    for r in sorted(s["rows"], key=lambda r: int("".join(c for c in r["id"] if c.isdigit()) or 0)):
        out.append(f"  {r['id']:>4} {r['priority']:<8} response={r['response']:7.1f}  wait={r['wait']:6.1f}  "
                   f"travel={r['travel']:7.1f}  slack={r['slack']:8.1f}  {'MET' if r['met'] else 'MISSED'}")
    if mc:
        out += ["", f"Monte Carlo robustness ({mc['runs']} sampled road worlds, plan kept fixed):",
                f"* runs in which every planned route was passable: {mc['all_passable_pct']:.1f}%",
                f"* mean deadlines met: {mc['mean_deadline_pct']:.1f}% (5th pct {mc['p5_deadline_pct']:.1f}%)",
                f"* mean response time of reached incidents: {mc['mean_response']:.1f} s",
                f"* per-assignment probability that the route hits a blocked road: "
                + ", ".join(f"{k} {v:.0%}" for k, v in mc["blocked_rate"].items() if v > 0)]
    if config:
        out += ["", "Configuration: " + config]
    return "\n".join(out) + "\n"


def monte_carlo(plan, scenario, model, runs: int = 1000, seed: int = 0) -> dict:
    """Sample a 'true' state for every road (status from the Bayesian posterior, traffic from the
    HMM prediction), then replay the FIXED plan. A route over a sampled-blocked road fails; the
    responder is then considered stuck and its later assignments fail too (no re-planning)."""
    rng = random.Random(seed)
    inc = {i.id: i for i in scenario.incidents}
    resp = {r.id: r for r in scenario.responders}
    ordered = sorted(plan, key=lambda a: a["time"])
    n = len(scenario.incidents)
    pcts, responses, all_ok = [], [], 0
    blocked_count = defaultdict(int)
    for _ in range(runs):
        times = {}
        sample = lambda u, v: times.setdefault((u, v), model.sample_time(u, v, rng))
        free = {r: resp[r].available_at for r in resp}
        stuck, met, ok = set(), 0, True
        for a in ordered:
            rid, i = a["responder_id"], inc[a["incident_id"]]
            if rid in stuck:
                ok = False
                continue
            travel = sum(sample(u, v) for u, v in zip(a["path"], a["path"][1:]))
            if math.isinf(travel):
                stuck.add(rid)
                blocked_count[f"{rid}->{i.id}"] += 1
                ok = False
                continue
            arrival = max(a["time"], free[rid]) + travel
            free[rid] = arrival + i.duration
            met += arrival <= i.deadline + 1e-9
            responses.append(arrival - i.timestamp)
        pcts.append(100.0 * met / n)
        all_ok += ok
    pcts.sort()
    return {"runs": runs, "all_passable_pct": 100.0 * all_ok / runs,
            "mean_deadline_pct": st.mean(pcts), "p5_deadline_pct": pcts[int(0.05 * (runs - 1))],
            "mean_response": st.mean(responses) if responses else float("nan"),
            "blocked_rate": {f"{a['responder_id']}->{a['incident_id']}":
                             blocked_count[f"{a['responder_id']}->{a['incident_id']}"] / runs for a in ordered}}
