"""Online, event-driven dispatcher (rolling-horizon planning).

The system must NOT use knowledge of future incidents. We therefore simulate time:

  Events = incident timestamps  ∪  moments at which a responder becomes free.
  At every event time t:
    1. pending = incidents with timestamp <= t that are not yet assigned
    2. build CSP domains: for every pending incident and every capable responder,
       start = max(t, responder free time), route via A* from the responder's location
    3. solve the CSP (allocation.solve)
    4. COMMIT only assignments whose responder can leave now (start == t).
       Assignments to busy responders are a *tentative* plan: they are re-decided at the
       next event, when new information (new incidents, freed responders) may change the answer.

Assumptions:
  * After finishing an incident, a responder stays at the incident node (no return to base).
  * A committed dispatch is never cancelled/re-routed (no pre-emption).
  * Road beliefs are fixed for the whole run (reports/traffic are only given at t=0).
  * One responder per incident; an incident needs exactly one capability.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

from .allocation import Option, solve

EPS = 1e-9


@dataclass
class Assignment:
    responder_id: str
    incident_id: str
    path: list
    start: float
    arrival: float
    finish: float
    decided_at: float

    def to_plan_entry(self) -> dict:
        return {"responder_id": self.responder_id, "incident_id": self.incident_id,
                "path": list(self.path), "time": self.start}


class Dispatcher:
    def __init__(self, scenario, router, time_fn, node_limit: int = 200_000):
        """router picks the (risk-averse) path; time_fn(u, v) gives the EXPECTED travel time
        used for arrival estimates, so planned timing is not inflated by the risk penalty."""
        self.sc = scenario
        self.router = router
        self.time_fn = time_fn
        self.node_limit = node_limit
        self.log = []

    def _domains(self, pending, t, loc, free):
        domains = {}
        for inc in pending:
            opts = []
            for r in self.sc.responders:
                if inc.capability not in r.capabilities:
                    continue
                path, _ = self.router.route(loc[r.id], inc.location)
                if path is None:
                    continue
                travel = sum(self.time_fn(u, v) for u, v in zip(path, path[1:]))
                start = max(t, free[r.id])
                opts.append(Option(r.id, start, start + travel, tuple(path)))
            domains[inc.id] = opts
        return domains

    def run(self):
        loc = {r.id: r.location for r in self.sc.responders}
        free = {r.id: r.available_at for r in self.sc.responders}
        assigned = {}

        events = [i.timestamp for i in self.sc.incidents] + list(free.values())
        heapq.heapify(events)
        last_t = None
        while events:
            t = heapq.heappop(events)
            if last_t is not None and t <= last_t + EPS:
                continue                                       # duplicate event time
            last_t = t
            pending = [i for i in self.sc.incidents if i.timestamp <= t + EPS and i.id not in assigned]
            if not pending:
                continue
            domains = self._domains(pending, t, loc, free)
            solution, info = solve(pending, domains, self.node_limit)

            committed = []
            for inc in pending:
                opt = solution.get(inc.id)
                if opt is None or opt.start > t + EPS:
                    continue                                   # wait: decided again at a later event
                a = Assignment(opt.responder_id, inc.id, list(opt.path), opt.start, opt.arrival,
                               opt.arrival + inc.duration, t)
                assigned[inc.id] = a
                loc[opt.responder_id] = inc.location
                free[opt.responder_id] = a.finish
                heapq.heappush(events, a.finish)
                committed.append(f"{inc.id}->{opt.responder_id}")
            self.log.append({
                "t": t, "pending": [i.id for i in pending], "committed": committed,
                "tentative": {i: (o.responder_id if o else None) for i, o in solution.items()
                              if i not in assigned},
                "no_option": [i for i, d in domains.items() if not d],
                "csp_nodes": info["nodes"], "optimal": info["optimal"],
            })

        unhandled = [i for i in self.sc.incidents if i.id not in assigned]
        ordered = sorted(assigned.values(), key=lambda a: (a.start, a.incident_id))
        return ordered, unhandled

    def log_text(self) -> str:
        out = []
        for e in self.log:
            out.append(f"t={e['t']:8.1f}s pending={e['pending']} committed={e['committed']} "
                       f"tentative={e['tentative']} no_option={e['no_option']} "
                       f"csp_nodes={e['csp_nodes']} optimal={e['optimal']}")
        return "\n".join(out)
