"""Assignment 2: tabular Q-learning for the repositioning decision (course: 11. Reinforcement Learning).

MDP view (a semi-MDP: one 'step' = from one decision of a responder to its next decision)
  s  : state at a decision moment (ers/policies.py::state_of)
  a  : STAY / STATION / HOT
  r  : collected between this decision and the responder's next one:
         +1 if the responder was dispatched and ITS OWN arrival met the incident deadline,
          0 otherwise (not dispatched, or late)
  s' : state at the responder's next decision; terminal when its shift (or the day) ends.

Why model-free Q-learning and not value iteration (slides 10)? Value iteration needs T(s,a,s') and
R(s,a,s'). Those depend on the hidden incident process, which we are not allowed to use. We can only
sample it by simulating days -> exactly the setting of Q-learning: learn Q* from samples.

Update after every observed transition (s, a, r, s'):
    sample  = r + gamma * max_a' Q(s', a')          (sample = r for a terminal s')
    Q(s, a) <- (1 - alpha) Q(s, a) + alpha * sample
with a decreasing learning rate alpha = max(alpha_min, 1 / N(s, a)^alpha_power)
(slides: 'decreasing learning rate gives converging averages').

Exploration: epsilon-greedy, epsilon decays linearly over training (slides: 'lower epsilon over time').
Evaluation: epsilon = 0 and NO updates (frozen table).

One table is shared by all 30 responders (they differ only through the 'rtype' state feature).
Every responder therefore learns from the experience of all others. Each of them treats the others
as part of the environment ('independent learners'), which breaks the Markov assumption a bit:
discussed as a limitation.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict

from .policies import ACTIONS, ACTION_NAMES


class QLearner:
    learning = True
    name = "qlearning"

    def __init__(self, gamma=0.5, epsilon=0.2, alpha_min=0.02, alpha_power=0.7, seed=0, init=0.0):
        self.gamma = gamma
        self.epsilon = epsilon
        self.alpha_min = alpha_min
        self.alpha_power = alpha_power
        self.init = init
        self.q = defaultdict(lambda: {a: init for a in ACTIONS})
        self.n = defaultdict(lambda: {a: 0 for a in ACTIONS})
        self.rng = random.Random(seed)
        self.frozen = False
        self.updates = 0

    # --- acting -------------------------------------------------------------------------------
    def greedy(self, state):
        q = self.q[state] if state in self.q else {a: self.init for a in ACTIONS}
        best = max(q.values())
        # deterministic tie-break: lowest action id (STAY) -> an unseen state behaves like the baseline
        return min(a for a in ACTIONS if q[a] == best)

    def choose(self, state):
        if not self.frozen and self.rng.random() < self.epsilon:
            return self.rng.choice(ACTIONS)
        return self.greedy(state)

    # --- learning -----------------------------------------------------------------------------
    def update(self, s, a, r, s_next):
        """s_next = None for a terminal transition."""
        if self.frozen:
            return
        self.n[s][a] += 1
        alpha = max(self.alpha_min, 1.0 / self.n[s][a] ** self.alpha_power)
        future = 0.0 if s_next is None else max(self.q[s_next].values())
        sample = r + self.gamma * future
        self.q[s][a] = (1 - alpha) * self.q[s][a] + alpha * sample
        self.updates += 1

    # --- persistence --------------------------------------------------------------------------
    def to_json(self) -> dict:
        return {"gamma": self.gamma, "alpha_min": self.alpha_min, "alpha_power": self.alpha_power,
                "init": self.init, "actions": {str(a): ACTION_NAMES[a] for a in ACTIONS},
                "state_fields": ["block", "rtype", "where", "covered", "load"],
                "table": [{"state": list(s), "q": {str(a): v for a, v in q.items()},
                           "visits": {str(a): self.n[s][a] for a in ACTIONS}}
                          for s, q in sorted(self.q.items())]}

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        agent = cls(gamma=d["gamma"], epsilon=0.0, alpha_min=d["alpha_min"],
                    alpha_power=d["alpha_power"], init=d["init"])
        for row in d["table"]:
            s = tuple(row["state"])
            agent.q[s] = {int(a): v for a, v in row["q"].items()}
            agent.n[s] = {int(a): v for a, v in row["visits"].items()}
        agent.frozen = True
        return agent
