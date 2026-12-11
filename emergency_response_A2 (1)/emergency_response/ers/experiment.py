"""Assignment 2: helpers to run a policy on many generated days and summarise the results."""
from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent / "pack"
if str(PACK) not in sys.path:
    sys.path.insert(0, str(PACK))

from incident_generator import IncidentGenerator  # noqa: E402  (supplied file, see pack/)

from .simulator import DaySimulator  # noqa: E402

CITY = PACK / "city"


def run_day(world, policy, seed, split, day, demand_scale=1.0, **kw):
    """One fresh generator per simulated day (as the pack README asks)."""
    source = IncidentGenerator(seed=seed, split=split, day=day, demand_scale=demand_scale)
    if hasattr(policy, "start_day"):          # e.g. the random policy: its own random stream per day
        policy.start_day(seed, split, day)
    sim = DaySimulator(world, policy, source, **kw)
    stats = sim.run()
    stats.update(seed=seed, split=split, day=day)
    return stats, sim


def run_days(world, policy, seed, split, days, demand_scale=1.0, **kw):
    out = []
    for d in days:
        stats = run_day(world, policy, seed, split, d, demand_scale=demand_scale, **kw)[0]
        stats["demand_scale"] = demand_scale
        out.append(stats)
    return out


# ---------------------------------------------------------------------------- parallel evaluation
# Evaluating a FROZEN policy: every day is independent (fresh generator, the policy does not change),
# so days can be simulated in separate processes and the results are identical to a sequential run.
# Training can NOT be split like this: day k+1 must use the Q-table updated by day k.
_WORKER = {}


def _init_worker(spec):
    from a2_evaluate import make_policy          # imported here: the worker builds its own copy
    from .simulator import World
    _WORKER["world"] = World(CITY)
    _WORKER["policy"] = make_policy(spec)


def _run_one(args):
    seed, split, day, demand_scale = args
    return run_days(_WORKER["world"], _WORKER["policy"], seed, split, [day], demand_scale)[0]


def run_days_parallel(spec, seed, split, days, demand_scale=1.0, workers=1):
    """Same result as run_days(world, make_policy(spec), ...), using `workers` processes.
    `spec` is the policy string of a2_evaluate.py ('stay', 'q:models/x.json', ...)."""
    import multiprocessing as mp
    jobs = [(seed, split, d, demand_scale) for d in days]
    if workers <= 1:
        _init_worker(spec)
        return [_run_one(j) for j in jobs]
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(spec,)) as pool:
        return pool.map(_run_one, jobs, chunksize=1)   # map keeps the order of the days


METRICS = ("deadline_pct", "critical_pct", "avg_response", "unhandled", "overtime_s", "reposition_drive_s")


def critical_pct(s):
    met, n = s["by_priority"].get("Critical", [0, 0])
    return 100.0 * met / n if n else float("nan")


def summarise(rows):
    """Mean and standard deviation over days of the main metrics."""
    out = {}
    for m in METRICS:
        vals = [critical_pct(r) if m == "critical_pct" else r[m] for r in rows]
        out[m] = (st.mean(vals), st.stdev(vals) if len(vals) > 1 else 0.0)
    return out


def paired_difference(a_rows, b_rows, metric="deadline_pct"):
    """Per-day difference b - a on the SAME days (paired comparison): mean, sd, #days b better/worse."""
    pick = (lambda r: critical_pct(r)) if metric == "critical_pct" else (lambda r: r[metric])
    diffs = [pick(b) - pick(a) for a, b in zip(a_rows, b_rows)]
    assert all((a["split"], a["day"]) == (b["split"], b["day"]) for a, b in zip(a_rows, b_rows))
    sd = st.stdev(diffs) if len(diffs) > 1 else 0.0
    return {"mean": st.mean(diffs), "sd": sd, "se": sd / len(diffs) ** 0.5,
            "better": sum(d > 1e-9 for d in diffs), "worse": sum(d < -1e-9 for d in diffs), "n": len(diffs)}
