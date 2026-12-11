"""Assignment 2: where does an idle responder wait? (the decision the RL component learns)

Decision moment: a responder becomes idle while on duty (job finished, shift started) AND the planner
did not immediately give it a new job, or it has been idle for REDECIDE seconds without a dispatch.
(If it is dispatched straight away, where it would have waited does not matter, so no decision.)

Actions (same for every policy, so they are directly comparable):
  STAY    : wait where you are (Assignment 1 behaviour, our BASELINE)
  STATION : drive back to the home station
  HOT     : drive to the centre of the 'hot' district: the district with the most released incidents
            in the last WINDOW seconds that need at least one skill this responder has.
            If there were no such incidents, HOT behaves like STAY.

A repositioning move never blocks dispatch: a moving responder can be sent to an incident; it then
departs from the next node on its route (see ers/simulator.py).

State (only public information + incidents released so far; no seeds, no future rows):
  block   : 2-hour block of the day, 0..5          (demand has a daily rhythm)
  rtype   : Ambulance / FireTruck / PoliceUnit, 0..2
  where   : 0 = no relevant recent demand, 1 = already in the hot district, 2 = elsewhere
  covered : 1 if another idle on-duty responder of the same type is already in (or driving to)
            the hot district, else 0
  load    : number of relevant incidents in the window: 0 = <LOW, 1 = <HIGH, 2 = >=HIGH
That gives 6 * 3 * 3 * 2 * 3 = 324 states and 3 actions -> a Q-table of 972 numbers.
"""
from __future__ import annotations

import random
from collections import deque

STAY, STATION, HOT = 0, 1, 2
ACTIONS = (STAY, STATION, HOT)
ACTION_NAMES = {STAY: "stay", STATION: "station", HOT: "hot"}
TYPES = {"Ambulance": 0, "FireTruck": 1, "PoliceUnit": 2}

WINDOW = 1800.0
LOW, HIGH = 6, 12


class DemandTracker:
    """Incidents released in the last WINDOW seconds (public, already-known information)."""

    def __init__(self, districts, window: float = WINDOW):
        self.districts = districts
        self.window = window
        self.recent = deque()          # (timestamp, district, skills)

    def add(self, incident):
        self.recent.append((incident.timestamp, self.districts.of[incident.location], incident.skills))

    def counts(self, t: float, capabilities) -> dict:
        while self.recent and self.recent[0][0] < t - self.window:
            self.recent.popleft()
        out = {d: 0 for d in self.districts.ids}
        for _, d, skills in self.recent:
            if skills & capabilities:
                out[d] += 1
        return out

    def hot(self, t: float, capabilities):
        """(hot district or None, number of relevant incidents in the window)."""
        c = self.counts(t, capabilities)
        total = sum(c.values())
        if total == 0:
            return None, 0
        return max(c, key=lambda d: (c[d], -d)), total


def state_of(sim, r, t):
    hot, n = sim.demand.hot(t, r.capabilities)
    block = min(5, int(t // 7200))
    if hot is None:
        where = 0
    else:
        where = 1 if sim.districts.of[sim.node_of(r.id, t)] == hot else 2
    covered = 0
    if hot is not None:
        for other in sim.responders:
            if other.id != r.id and other.type == r.type and sim.idle_on_duty(other.id, t) \
                    and sim.districts.of[sim.destination(other.id)] == hot:
                covered = 1
                break
    load = 0 if n < LOW else (1 if n < HIGH else 2)
    return (block, TYPES.get(r.type, 0), where, covered, load)


def target_of(sim, r, t, action):
    """Node the responder should drive to for this action (None = stay)."""
    if action == STATION:
        return r.home
    if action == HOT:
        hot, _ = sim.demand.hot(t, r.capabilities)
        return None if hot is None else sim.districts.centre[hot]
    return None


class FixedPolicy:
    """Always the same action (STAY = Assignment 1 baseline)."""
    learning = False

    def __init__(self, action):
        self.action = action
        self.name = ACTION_NAMES[action]

    def choose(self, state):
        return self.action


class RandomPolicy:
    learning = False
    name = "random"

    def __init__(self, seed=0):
        self.seed = seed
        self.rng = random.Random(seed)

    def start_day(self, seed, split, day):
        """Own random stream per day, so a day gives the same result whether days run in sequence or in
        parallel (string seeds are hashed deterministically by Python's random module)."""
        self.rng = random.Random(f"{self.seed}:{seed}:{split}:{day}")

    def choose(self, state):
        return self.rng.choice(ACTIONS)
