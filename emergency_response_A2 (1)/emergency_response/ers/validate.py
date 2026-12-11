"""Independent validation of a plan.json against a scenario.

Deliberately does NOT reuse dispatcher state: it re-derives everything from the plan file,
so a bug in the dispatcher cannot hide itself.

ERRORS (plan is invalid):
  E1 schema: missing/ill-typed fields
  E2 unknown responder or incident id
  E3 incident assigned more than once
  E4 responder lacks the required capability
  E5 path empty, or uses a road that does not exist (directed!)
  E6 path does not start at the responder's location at that moment
     (start location, or the location of its previous incident)
  E7 path does not end at the incident location
  E8 dispatch before the incident is known (time < timestamp)
  E9 responder dispatched while still busy (before initial availability, or before the
     previous incident is finished: previous arrival + time_required)

WARNINGS (valid, but worth reporting):
  W1 path uses a road the Bayesian model considers blocked (P(Blocked) > threshold)
  W2 expected arrival after the deadline
  W3 incident never assigned

Limitation: E9 and W2 depend on EXPECTED travel times; the true times are uncertain.
See montecarlo.py for how the plan behaves when road states are sampled.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class ValidationReport:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    arrivals: dict = field(default_factory=dict)   # incident_id -> expected arrival

    @property
    def valid(self) -> bool:
        return not self.errors

    def text(self) -> str:
        lines = [f"VALID: {self.valid}  ({len(self.errors)} errors, {len(self.warnings)} warnings)"]
        lines += [f"  ERROR   {e}" for e in self.errors]
        lines += [f"  WARNING {w}" for w in self.warnings]
        return "\n".join(lines)


def validate_plan(plan, scenario, model, eps: float = 1e-6) -> ValidationReport:
    rep = ValidationReport()
    g = scenario.graph
    responders = {r.id: r for r in scenario.responders}
    incidents = {i.id: i for i in scenario.incidents}

    if not isinstance(plan, list):
        rep.errors.append("E1 plan must be a JSON list")
        return rep

    seen, per_responder = set(), defaultdict(list)
    for k, a in enumerate(plan):
        tag = f"entry {k}"
        if not isinstance(a, dict) or not all(key in a for key in ("responder_id", "incident_id", "path", "time")):
            rep.errors.append(f"E1 {tag}: needs responder_id, incident_id, path, time")
            continue
        if not isinstance(a["path"], list) or not isinstance(a["time"], (int, float)) or math.isnan(a["time"]):
            rep.errors.append(f"E1 {tag}: path must be a list and time a number")
            continue
        rid, iid = a["responder_id"], a["incident_id"]
        tag = f"{rid}->{iid}"
        if rid not in responders or iid not in incidents:
            rep.errors.append(f"E2 {tag}: unknown responder or incident id")
            continue
        if iid in seen:
            rep.errors.append(f"E3 {iid} assigned more than once")
        seen.add(iid)
        inc, path = incidents[iid], a["path"]
        if inc.capability not in responders[rid].capabilities:
            rep.errors.append(f"E4 {tag}: {rid} lacks '{inc.capability}'")
        if not path:
            rep.errors.append(f"E5 {tag}: empty path")
            continue
        missing = [(u, v) for u, v in zip(path, path[1:]) if (u, v) not in g.roads]
        if missing:
            rep.errors.append(f"E5 {tag}: non-existent road(s) {missing}")
        if path[-1] != inc.location:
            rep.errors.append(f"E7 {tag}: path ends at {path[-1]}, incident is at {inc.location}")
        if a["time"] + eps < inc.timestamp:
            rep.errors.append(f"E8 {tag}: dispatched at {a['time']} before incident known at {inc.timestamp}")
        blocked = [(u, v) for u, v in zip(path, path[1:]) if (u, v) in g.roads and not model.usable(u, v)]
        if blocked:
            rep.warnings.append(f"W1 {tag}: uses road(s) believed blocked {blocked}")
        per_responder[rid].append(a)

    # temporal / spatial consistency per responder
    for rid, items in per_responder.items():
        loc, free = responders[rid].location, responders[rid].available_at
        for a in sorted(items, key=lambda x: x["time"]):
            inc, path, tag = incidents[a["incident_id"]], a["path"], f"{rid}->{a['incident_id']}"
            if path[0] != loc:
                rep.errors.append(f"E6 {tag}: path starts at {path[0]}, responder is at {loc}")
            if a["time"] + eps < free:
                rep.errors.append(f"E9 {tag}: starts at {a['time']:.1f} but responder busy until {free:.1f}")
            travel = sum(model.expected_time(u, v) if (u, v) in g.roads else math.inf
                         for u, v in zip(path, path[1:]))
            arrival = a["time"] + travel
            rep.arrivals[inc.id] = arrival
            if arrival > inc.deadline + eps:
                rep.warnings.append(f"W2 {tag}: expected arrival {arrival:.1f}s > deadline {inc.deadline:.0f}s")
            loc, free = inc.location, arrival + inc.duration

    for iid in sorted(set(incidents) - seen, key=lambda x: int("".join(c for c in x if c.isdigit()) or 0)):
        rep.warnings.append(f"W3 {iid} ({incidents[iid].priority}, {incidents[iid].capability}) not assigned")
    return rep
