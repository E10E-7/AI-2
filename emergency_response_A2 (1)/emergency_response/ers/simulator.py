"""Assignment 2: online simulation of one 12-hour day.

What changed compared with the Assignment 1 dispatcher (ers/dispatcher.py)?
  * Incidents are not read from a file in advance. They are RELEASED by the supplied generator through
    release_until(t) (or replayed from incidents.csv with the same rule). The planner only ever sees
    released incidents. We poll every `dt` seconds (default 1 s; generator timestamps are integers,
    so no release is delayed).
  * Responders have SHIFTS. We separate two questions: on duty? (roster, ers/shifts.py) and free?
    (state below). Only on-duty responders may depart.
  * Incidents may need SEVERAL skills -> teams (ers/teams.py). Work starts when the last member is on
    scene; all members stay busy until the work is done.
  * After a job an idle responder no longer simply stays where it is: a POLICY decides where it waits
    (ers/policies.py). The baseline policy STAY reproduces the Assignment 1 behaviour.
  * Routes come from a precomputed travel-time table (ers/network.py) built on the same Bayes + HMM
    road beliefs as before.

Responder states:
  off    : off duty, at its home station (assumption: it drives home after its shift)
  idle   : on duty, waiting at `loc`
  moving : on duty, repositioning towards `loc`; can be dispatched, departs from the next node on its route
  busy   : driving to / working on an incident until `t_loc`

Rolling horizon, as in Assignment 1: at every planning moment the CSP assigns teams to ALL pending
incidents, but only teams whose members can all leave now are committed. Teams that would need a
responder that is still busy or not yet on duty are tentative and are re-decided at the next event.

Travel times are EXPECTED times (deterministic replay). The true travel time is uncertain; see
the Assignment 1 Monte Carlo for that analysis. Listed as a limitation.
"""
from __future__ import annotations

import heapq
import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .data import incident_from_row, load_scenario
from .districts import Districts
from .network import TravelTimes
from .policies import ACTION_NAMES, DemandTracker, FixedPolicy, STAY, state_of, target_of
from .roads import RoadConditionModel
from .shifts import next_on_duty, on_duty, shift_end
from .teams import build_domain, solve

HORIZON = 12 * 3600
LOOKAHEAD = 900.0       # tentative options only for responders free (or on duty) within 15 min (tuned on validation days, baseline policy)
EPS = 1e-9

# event kinds, processed in this order when they happen at the same time
SHIFT_END, FINISH, ARRIVE, SHIFT_START, REDECIDE = range(5)


class World:
    """Everything that is fixed across days: city, road beliefs, travel times, districts, roster."""

    def __init__(self, city_dir, block_threshold=0.5, risk_weight=1.0):
        self.scenario = load_scenario(city_dir)
        self.model = RoadConditionModel(self.scenario, block_threshold, risk_weight)
        self.travel = TravelTimes(self.scenario.graph, self.model.cost, self.model.expected_time)
        self.districts = Districts(self.scenario.graph, self.travel)
        self.responders = self.scenario.responders


class ReplaySource:
    """Releases rows of an incidents.csv with the generator's rule (timestamp <= t, each once)."""

    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda r: float(r["timestamp"]))
        self.i, self.t = 0, 0.0

    def release_until(self, t):
        if t < self.t:
            raise ValueError("time must be nondecreasing")
        out = []
        while self.i < len(self.rows) and float(self.rows[self.i]["timestamp"]) <= t:
            out.append(dict(self.rows[self.i]))
            self.i += 1
        self.t = t
        return out


@dataclass
class RState:
    mode: str = "off"
    loc: str = ""
    t_loc: float = 0.0
    route: list = field(default_factory=list)     # [(node, time reached)] while moving
    ver: int = 0
    sa: tuple | None = None                        # (state, action) waiting for its Q update
    reward: float = 0.0


class DaySimulator:
    def __init__(self, world, policy=None, source=None, dt=1.0, node_limit=2000, redecide=1800.0,
                 horizon=HORIZON, keep_log=False):
        self.w = world
        self.policy = policy or FixedPolicy(STAY)
        self.source = source
        self.dt = dt
        self.node_limit = node_limit
        self.redecide = redecide
        self.horizon = horizon
        self.keep_log = keep_log

        self.responders = world.responders
        self.rmap = {r.id: r for r in self.responders}
        self.districts = world.districts
        self.demand = DemandTracker(world.districts)
        self.st = {r.id: RState(loc=r.home) for r in self.responders}

        self.incidents = {}          # id -> Incident (released only)
        self.pending = []            # ids of released, unassigned incidents
        self.result = {}             # incident id -> dict(team, arrival, ...)
        self.plan = []               # plan.json entries (one per team member)
        self.moves = []              # executed repositioning moves
        self.decisions = Counter()   # action -> count
        self.transitions = 0
        self.csp_calls = self.csp_nonoptimal = 0
        self.overtime = 0.0
        self.log = []

        self._heap, self._seq = [], itertools.count()
        self._need_plan, self._next_plan = False, math.inf
        self._to_decide = []

    # ------------------------------------------------------------------ helpers used by policies
    def node_of(self, rid, t):
        """Node where the responder is now, or the next node it reaches if it is driving."""
        s = self.st[rid]
        if s.mode == "moving":
            return next((n for n, tn in s.route if tn >= t - EPS), s.loc)
        return s.loc

    def destination(self, rid):
        return self.st[rid].loc

    def idle_on_duty(self, rid, t):
        return self.st[rid].mode in ("idle", "moving")

    # ------------------------------------------------------------------ events
    def _push(self, t, kind, rid, ver=None):
        heapq.heappush(self._heap, (t, kind, next(self._seq), rid, ver))

    def _availability(self, r, t):
        """(origin node, departure time, free_now) for planning, or None."""
        s = self.st[r.id]
        if s.mode == "idle":
            origin, start, free_now = s.loc, t, True
        elif s.mode == "moving":
            origin, start = next(((n, tn) for n, tn in s.route if tn >= t - EPS), (s.loc, s.t_loc))
            start, free_now = max(start, t), True
        elif s.mode == "busy":
            origin, start, free_now = s.loc, s.t_loc, False
        else:
            origin, start, free_now = r.home, next_on_duty(r, t), False
        if not on_duty(r, start):                 # would only be free after its shift: next shift, from home
            origin, start, free_now = r.home, next_on_duty(r, start), False
        if math.isinf(start) or start - t > LOOKAHEAD:
            return None
        return origin, start, free_now

    def _decide(self, rid, t):
        r, s = self.rmap[rid], self.st[rid]
        state = state_of(self, r, t)
        if s.sa is not None:
            self._learn(s, state)
        action = self.policy.choose(state)
        self.decisions[ACTION_NAMES[action]] += 1
        s.sa, s.reward = (state, action), 0.0
        s.ver += 1
        here, t0 = self.node_of(rid, t), t
        if s.mode == "moving":                   # re-decision while driving: continue from the next node
            t0 = max(t, next((tn for n, tn in s.route if n == here), t))
            self._truncate_move(rid, t)
        target = target_of(self, r, t, action)
        path = self.w.travel.path(here, target) if target and target != here else None
        if path and len(path) > 1:
            route, tn = [], t0
            for u, v in zip(path, path[1:]):
                tn += self.w.model.expected_time(u, v)
                route.append((v, tn))
            s.mode, s.loc, s.t_loc, s.route = "moving", target, tn, route
            self.moves.append({"responder_id": rid, "path": path, "time": t0, "action": ACTION_NAMES[action]})
            self._push(tn, ARRIVE, rid, s.ver)
        else:
            s.mode, s.loc, s.t_loc, s.route = "idle", here, t0, []
        self._push(t + self.redecide, REDECIDE, rid, s.ver)
        if self.keep_log:
            self.log.append(f"t={t:7.0f} {rid} state={state} -> {ACTION_NAMES[action]} "
                            f"{'to ' + target if target else ''}")

    def _learn(self, s, next_state):
        if getattr(self.policy, "learning", False):
            st, a = s.sa
            self.policy.update(st, a, s.reward, next_state)
        self.transitions += 1
        s.sa = None

    def _go_off(self, rid, t):
        s = self.st[rid]
        if s.sa is not None:
            self._learn(s, None)                 # terminal: the shift is over
        if s.mode == "moving":
            self._truncate_move(rid, t)
        s.mode, s.loc, s.t_loc, s.route = "off", self.rmap[rid].home, t, []
        s.ver += 1

    def _truncate_move(self, rid, t):
        """Record only the part of a repositioning move that was actually driven (validator)."""
        s = self.st[rid]
        here = self.node_of(rid, t)
        move = next(m for m in reversed(self.moves) if m["responder_id"] == rid)
        move["path"] = move["path"][:move["path"].index(here) + 1]

    def _handle(self, t, kind, rid, ver):
        r, s = self.rmap[rid], self.st[rid]
        if kind == FINISH and s.mode == "busy" and ver == s.ver:
            self._need_plan = True
            if on_duty(r, t):
                s.mode, s.t_loc = "idle", t
                self._to_decide.append(rid)      # decided AFTER planning: maybe it is dispatched at once
            else:
                self._go_off(rid, t)
        elif kind == ARRIVE and s.mode == "moving" and ver == s.ver:
            s.mode, s.t_loc, s.route = "idle", t, []
        elif kind == SHIFT_START and s.mode == "off":
            self._need_plan = True
            s.mode, s.loc, s.t_loc = "idle", r.home, t
            self._to_decide.append(rid)
        elif kind == SHIFT_END and s.mode in ("idle", "moving") and not on_duty(r, t):
            self._need_plan = True
            self._go_off(rid, t)
        elif kind == REDECIDE and s.mode in ("idle", "moving") and ver == s.ver:
            self._decide(rid, t)

    # ------------------------------------------------------------------ planning
    def _plan(self, t):
        if not self.pending:
            return
        cands = []
        for r in self.responders:
            av = self._availability(r, t)
            if av:
                cands.append((r, av[0], av[1], av[2]))
        free_now = {r.id for r, _, _, f in cands if f}
        incs = [self.incidents[i] for i in self.pending]
        domains = {i.id: build_domain(i, [(r, o, s) for r, o, s, _ in cands], self.w.travel.time)
                   for i in incs}
        solution, info = solve(incs, domains, self.node_limit)
        self.csp_calls += 1
        self.csp_nonoptimal += not info["optimal"]
        committed = []
        for inc in incs:
            team = solution.get(inc.id)
            if team is None:
                continue
            if team.ids <= free_now:
                self._dispatch(inc, team, t)
                committed.append(inc.id)
            else:
                self._next_plan = min(self._next_plan, max(m.start for m in team.members))
        self.pending = [i for i in self.pending if i not in committed]

    def _dispatch(self, inc, team, t):
        finish = team.arrival + inc.duration
        for m in team.members:
            r, s = self.rmap[m.responder_id], self.st[m.responder_id]
            if s.mode == "moving":
                self._truncate_move(r.id, t)
            s.reward += 1.0 if m.arrival <= inc.deadline + EPS else 0.0
            self.plan.append({"responder_id": r.id, "incident_id": inc.id,
                              "path": self.w.travel.path(m.origin, inc.location), "time": m.start})
            self.overtime += max(0.0, finish - shift_end(r, m.start))
            s.mode, s.loc, s.t_loc, s.route = "busy", inc.location, finish, []
            s.ver += 1
            self._push(finish, FINISH, r.id, s.ver)
        self.result[inc.id] = {"team": sorted(team.ids), "arrival": team.arrival, "finish": finish,
                               "decided_at": t, "own_arrivals": {m.responder_id: m.arrival for m in team.members}}

    # ------------------------------------------------------------------ main loop
    def run(self):
        for r in self.responders:
            for s0, e0 in r.shifts:
                self._push(s0, SHIFT_START, r.id)
                self._push(e0, SHIFT_END, r.id)
            if on_duty(r, 0.0):
                self.st[r.id].mode = "idle"
        self._to_decide = [r.id for r in self.responders if on_duty(r, 0.0)]
        next_poll = 0.0
        while True:
            poll = next_poll if next_poll <= self.horizon else math.inf
            t = min(self._heap[0][0] if self._heap else math.inf, poll, self._next_plan)
            if math.isinf(t):
                break
            while self._heap and self._heap[0][0] <= t + EPS:
                te, kind, _, rid, ver = heapq.heappop(self._heap)
                self._handle(t, kind, rid, ver)
            if poll <= t + EPS:
                for row in self.source.release_until(t):
                    inc = incident_from_row(row)
                    self.incidents[inc.id] = inc
                    self.pending.append(inc.id)
                    self.demand.add(inc)
                    self._need_plan = True
                next_poll += self.dt
            if self._need_plan or t >= self._next_plan - EPS:
                self._need_plan, self._next_plan = False, math.inf
                self._plan(t)
            # repositioning decisions only for responders that are still idle after planning
            for rid in self._to_decide:
                if self.st[rid].mode == "idle":
                    self._decide(rid, t)
            self._to_decide = []
        for s in self.st.values():                  # end of day: close open transitions
            if s.sa is not None:
                self._learn(s, None)
        return self.stats()

    # ------------------------------------------------------------------ statistics
    def stats(self) -> dict:
        prio = defaultdict(lambda: [0, 0])
        met = 0
        responses, waits = [], []
        multi = [0, 0]
        for iid, inc in self.incidents.items():
            res = self.result.get(iid)
            ok = res is not None and res["arrival"] <= inc.deadline + EPS
            met += ok
            prio[inc.priority][0] += ok
            prio[inc.priority][1] += 1
            if len(inc.skills) > 1:
                multi[0] += ok
                multi[1] += 1
            if res:
                responses.append(res["arrival"] - inc.timestamp)
                waits.append(res["decided_at"] - inc.timestamp)
        n = len(self.incidents)
        move_time = sum(sum(self.w.model.expected_time(u, v) for u, v in zip(m["path"], m["path"][1:]))
                        for m in self.moves)
        return {
            "incidents": n, "handled": len(self.result), "unhandled": n - len(self.result),
            "deadline_met": met, "deadline_pct": 100.0 * met / n if n else 100.0,
            "avg_response": sum(responses) / len(responses) if responses else float("nan"),
            "avg_dispatch_wait": sum(waits) / len(waits) if waits else float("nan"),
            "by_priority": {p: v for p, v in prio.items()},
            "multi_skill": multi,
            "responders_used": len({p["responder_id"] for p in self.plan}),
            "dispatches": len(self.plan),
            "overtime_s": self.overtime,
            "reposition_drive_s": move_time,
            "decisions": dict(self.decisions),
            "csp_calls": self.csp_calls, "csp_nonoptimal": self.csp_nonoptimal,
        }
