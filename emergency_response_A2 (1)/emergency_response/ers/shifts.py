"""Assignment 2: responder shifts (public roster, shifts.csv).

A shift row (start, end) means ON DUTY on the half-open interval [start, end), in seconds.
A responder may have several intervals; between them it is OFF DUTY.

Two separate questions, never mixed up in the simulator:
  * on duty?  -> roster question (this file), known in advance for the whole day
  * free?     -> operational question (simulator), depends on the jobs the responder is doing

Assumptions (documented in docs/ASSIGNMENT2.md):
  * A responder may only DEPART for a job while on duty.
  * A job that runs past the end of a shift is finished (overtime). We never abandon an incident.
  * Off duty, a responder is back at its home station; its next shift starts there.
  * A responder without any shift rows is always on duty (keeps Assignment 1 scenarios working).
"""
from __future__ import annotations

import math


def on_duty(responder, t: float) -> bool:
    if not responder.shifts:
        return True
    return any(s <= t < e for s, e in responder.shifts)


def shift_end(responder, t: float) -> float:
    """End of the shift that contains t (inf if always on duty, t itself if off duty)."""
    if not responder.shifts:
        return math.inf
    for s, e in responder.shifts:
        if s <= t < e:
            return e
    return t


def next_on_duty(responder, t: float) -> float:
    """Earliest time >= t at which the responder is on duty (inf if never again)."""
    if on_duty(responder, t):
        return t
    starts = [s for s, _ in responder.shifts if s > t]
    return min(starts) if starts else math.inf


def boundaries(responders) -> list:
    """All shift starts and ends, sorted (simulation events)."""
    out = set()
    for r in responders:
        for s, e in r.shifts:
            out.update((s, e))
    return sorted(out)
