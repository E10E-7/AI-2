"""Bayesian network for the (hidden) status of one directed road.

Structure:   Weather  ->  Status  ->  Report_1, Report_2, ..., Report_k

    P(Status | weather, reports) ∝ P(Status | weather) * Π_i P(report_i | Status)

Assumptions (defend these!):
  * Reports are conditionally independent given the true status (naive-Bayes style).
    In reality two citizens may copy each other -> evidence would be double-counted.
  * Each directed road has its own status (u->v and v->u are inferred separately).
  * If the weather of a road is observed (it is, in every report) we condition on it,
    so P(Weather) is not needed for that road. For roads WITHOUT reports the weather is
    unknown and we marginalise:  P(S) = Σ_w P(w) P(S | w).  This is where
    weather_prior is used.
"""
from __future__ import annotations

from collections import Counter

STATUSES = ("Open", "Congested", "Blocked")
SOURCE_TABLE = {"citizen": "citizen_report", "police": "police_report", "sensor": "sensor_report"}


def normalise(d: dict) -> dict:
    z = sum(d.values())
    if z <= 0:
        raise ValueError(f"cannot normalise {d}: evidence has zero probability")
    return {k: v / z for k, v in d.items()}


class RoadStatusModel:
    def __init__(self, cpts: dict):
        self.weather_prior = cpts["weather_prior"]
        self.status_given_weather = cpts["road_status_given_weather"]
        self.cpts = cpts

    def prior(self, weather: str | None = None) -> dict:
        """P(Status | weather), or P(Status) marginalised over weather if weather is None."""
        if weather is not None:
            return dict(self.status_given_weather[weather])
        return {s: sum(self.weather_prior[w] * self.status_given_weather[w][s]
                       for w in self.weather_prior) for s in STATUSES}

    def likelihood(self, report_source: str, reported: str, status: str) -> float:
        """P(reported status | true status) for one source."""
        table = self.cpts[SOURCE_TABLE[report_source.lower()]]
        return table[status][reported]          # rows = TRUE status, columns = REPORTED

    def posterior(self, reports: list, weather: str | None = None) -> dict:
        """P(Status | weather, reports). `reports` is a list of (source, reported_status)."""
        unnorm = {}
        prior = self.prior(weather)
        for s in STATUSES:
            p = prior[s]
            for source, reported in reports:
                p *= self.likelihood(source, reported, s)
            unnorm[s] = p
        return normalise(unnorm)


def road_weather(reports) -> str | None:
    """The weather recorded for one road. If reports disagree we take the majority
    (documented assumption: the data never disagrees in scenario1)."""
    if not reports:
        return None
    return Counter(r.weather for r in reports).most_common(1)[0][0]
