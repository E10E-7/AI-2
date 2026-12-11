"""Assignment 2: independent validation of a day's plan.json (+ moves.json).

Like the Assignment 1 validator it does NOT reuse simulator state: it re-derives everything from the
output files, the released incidents and the public roster, so a simulator bug cannot hide itself.

ERRORS
  F1 unknown responder or incident id
  F2 path empty / uses a non-existent directed road / does not end at the incident
  F3 departure before the incident was released (time < timestamp)
  F4 responder departs while OFF DUTY
  F5 the team of an incident does not cover all required skills
  F6 responder starts a job before its previous job is finished
     (finish = arrival of the LAST team member + time_required)
  F7 path does not start where the responder can be: home station (after a shift start), the
     location of its previous job, or a node of a repositioning move made since then
  F8 the same responder appears twice in one team
WARNINGS
  X1 incident never assigned        X2 team arrives after the deadline
"""
from __future__ import annotations

from collections import defaultdict

from .shifts import on_duty


def validate_day(plan, moves, incidents, responders, graph, time_fn, eps=1e-6):
    errors, warnings = [], []
    R = {r.id: r for r in responders}
    I = {i.id: i for i in incidents}
    by_inc = defaultdict(list)

    for k, e in enumerate(plan):
        rid, iid, path, t = e["responder_id"], e["incident_id"], e["path"], e["time"]
        if rid not in R or iid not in I:
            errors.append(f"F1 entry {k}: unknown id {rid}/{iid}")
            continue
        inc = I[iid]
        if not path or any((u, v) not in graph.roads for u, v in zip(path, path[1:])) \
                or path[-1] != inc.location:
            errors.append(f"F2 {rid}->{iid}: invalid path {path}")
            continue
        if t < inc.timestamp - eps:
            errors.append(f"F3 {rid}->{iid}: departs at {t:.1f} before release {inc.timestamp:.0f}")
        if not on_duty(R[rid], t):
            errors.append(f"F4 {rid}->{iid}: departs at {t:.1f} while off duty")
        arrival = t + sum(time_fn(u, v) for u, v in zip(path, path[1:]))
        by_inc[iid].append((rid, t, arrival, path))

    jobs = defaultdict(list)   # rid -> (start, finish, location)
    for iid, members in by_inc.items():
        inc = I[iid]
        ids = [m[0] for m in members]
        if len(set(ids)) != len(ids):
            errors.append(f"F8 {iid}: responder listed twice {ids}")
        caps = frozenset().union(*(R[m].capabilities for m in ids))
        if not inc.skills <= caps:
            errors.append(f"F5 {iid}: needs {sorted(inc.skills)}, team {ids} has {sorted(caps & inc.skills)}")
        team_arrival = max(m[2] for m in members)
        if team_arrival > inc.deadline + eps:
            warnings.append(f"X2 {iid} ({inc.priority}) arrives {team_arrival - inc.deadline:.0f}s late")
        for rid, t, _, path in members:
            jobs[rid].append((t, team_arrival + inc.duration, inc.location, path[0], iid))
    for iid in I:
        if iid not in by_inc:
            warnings.append(f"X1 {iid} never assigned")

    move_by_r = defaultdict(list)
    for m in moves:
        move_by_r[m["responder_id"]].append(m)
    for rid, js in jobs.items():
        js.sort()
        prev_finish, prev_loc = None, None
        for start, finish, loc, origin, iid in js:
            if prev_finish is not None and start < prev_finish - eps:
                errors.append(f"F6 {rid}->{iid}: departs {start:.1f} before previous job ends {prev_finish:.1f}")
            # where can the responder be? anchor = previous job location, or home after a later shift start
            anchor_t, places = (prev_finish or 0.0), {prev_loc} if prev_loc else set()
            shift_starts = [s for s, _ in R[rid].shifts if anchor_t - eps <= s <= start + eps]
            if prev_loc is None or shift_starts or not R[rid].shifts:
                places.add(R[rid].home)
            for m in move_by_r[rid]:
                if anchor_t - eps <= m["time"] <= start + eps:
                    places.update(m["path"])
            if origin not in places:
                errors.append(f"F7 {rid}->{iid}: starts at {origin}, expected one of {sorted(places)}")
            prev_finish, prev_loc = finish, loc
    return errors, warnings
