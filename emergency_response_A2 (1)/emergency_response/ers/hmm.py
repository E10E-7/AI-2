"""Hidden Markov Model for traffic level on a directed road.

Hidden state X_t in {Low, Medium, High}  (true traffic)
Observation E_t in {Low, Medium, High}   (noisy traffic measurement)

  initial    P(X_1)
  transition P(X_{t+1} | X_t)
  emission   P(E_t | X_t)

We use FILTERING (forward algorithm) to get P(X_T | e_1..e_T) after the last historic
observation, then PREDICTION one step ahead to obtain the belief at simulation time 0.
Viterbi (most likely state sequence) is provided for analysis/explanation, but the
planner uses the filtered/predicted distribution, because we want the belief about the
CURRENT state, not the most likely explanation of the past.
"""
from __future__ import annotations

import math


class TrafficHMM:
    def __init__(self, cpts: dict):
        self.states = list(cpts["initial"])
        self.pi = cpts["initial"]
        self.A = cpts["transition"]   # A[from][to]
        self.B = cpts["emission"]     # B[hidden][observed]

    # -- core operations -------------------------------------------------
    def predict(self, belief: dict, steps: int = 1) -> dict:
        """P(X_{t+k} | e_1..e_t) = belief · A^k"""
        for _ in range(steps):
            belief = {j: sum(belief[i] * self.A[i][j] for i in self.states) for j in self.states}
        return belief

    def update(self, predicted: dict, obs: str) -> tuple:
        """Bayes update with one observation; returns (normalised belief, P(obs | past))."""
        unnorm = {s: predicted[s] * self.B[s][obs] for s in self.states}
        z = sum(unnorm.values())
        return {s: v / z for s, v in unnorm.items()}, z

    def forward(self, observations: list) -> tuple:
        """Normalised forward messages for every step, plus log P(e_1..e_T)."""
        beliefs, loglik, belief = [], 0.0, None
        for t, obs in enumerate(observations):
            predicted = dict(self.pi) if t == 0 else self.predict(belief)
            belief, z = self.update(predicted, obs)
            loglik += math.log(z)
            beliefs.append(belief)
        return beliefs, loglik

    def filter(self, observations: list) -> dict:
        if not observations:
            return dict(self.pi)
        return self.forward(observations)[0][-1]

    def viterbi(self, observations: list) -> list:
        """Most likely hidden state sequence (log space)."""
        if not observations:
            return []
        lg = lambda p: math.log(p) if p > 0 else -math.inf
        delta = {s: lg(self.pi[s]) + lg(self.B[s][observations[0]]) for s in self.states}
        back = []
        for obs in observations[1:]:
            ptr, new = {}, {}
            for j in self.states:
                best = max(self.states, key=lambda i: delta[i] + lg(self.A[i][j]))
                ptr[j] = best
                new[j] = delta[best] + lg(self.A[best][j]) + lg(self.B[j][obs])
            back.append(ptr)
            delta = new
        state = max(delta, key=delta.get)
        path = [state]
        for ptr in reversed(back):
            state = ptr[state]
            path.append(state)
        return path[::-1]

    def stationary(self, iterations: int = 10_000, tol: float = 1e-12) -> dict:
        """Long-run distribution of the Markov chain; used for roads with no observations."""
        belief = dict(self.pi)
        for _ in range(iterations):
            nxt = self.predict(belief)
            if max(abs(nxt[s] - belief[s]) for s in self.states) < tol:
                return nxt
            belief = nxt
        return belief
