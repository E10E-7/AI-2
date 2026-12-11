"""Loading a scenario folder into plain Python objects.

Units (see scenario README): distances in metres, speeds in m/s, all times in seconds.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Road:
    """A *directed* road. Every two-way street appears twice in city_graph.json."""
    frm: str
    to: str
    distance: float  # metres
    speed: float     # metres / second
    road_type: str

    @property
    def base_time(self) -> float:
        """Free-flow travel time in seconds (Open road, Low traffic)."""
        return self.distance / self.speed


@dataclass
class Graph:
    nodes: dict          # node id -> {"x", "y", "type", "name"}
    roads: dict          # (from, to) -> Road
    adj: dict            # node id -> list of successor node ids

    def neighbours(self, u: str) -> list:
        return self.adj.get(u, [])

    def euclid(self, a: str, b: str) -> float:
        na, nb = self.nodes[a], self.nodes[b]
        return math.hypot(na["x"] - nb["x"], na["y"] - nb["y"])

    @property
    def max_speed(self) -> float:
        return max(r.speed for r in self.roads.values())


@dataclass
class Responder:
    id: str
    type: str
    location: str
    capabilities: frozenset
    available_at: float  # absolute simulation time (s) at which it is free
    home: str = ""       # station (start_location); Assignment 2: where shifts start
    shifts: tuple = ()   # Assignment 2: ((start, end), ...) on-duty intervals [start, end), seconds
                         # empty tuple = always on duty (Assignment 1 scenarios have no shifts.csv)


@dataclass
class Incident:
    id: str
    location: str
    priority: str
    deadline: float      # ABSOLUTE latest arrival time (s)
    capability: str
    timestamp: float     # time (s) at which the incident becomes known
    duration: float      # time (s) the responder is busy on site after arrival

    @property
    def skills(self) -> frozenset:
        """Assignment 2: required_capability may hold several ';'-separated skills.
        The incident is resolved only when ALL of them are on scene."""
        return frozenset(s.strip() for s in self.capability.split(";") if s.strip())


@dataclass
class RoadReport:
    frm: str
    to: str
    weather: str
    source: str
    status: str


@dataclass
class Scenario:
    name: str
    graph: Graph
    responders: list
    incidents: list
    reports: list
    traffic_obs: dict    # (from, to) -> list of observations ordered by observation_nr
    road_cpts: dict
    traffic_cpts: dict

    def responder(self, rid: str) -> Responder:
        return next(r for r in self.responders if r.id == rid)

    def incident(self, iid: str) -> Incident:
        return next(i for i in self.incidents if i.id == iid)


def _read_csv(path: Path) -> list:
    """Read a CSV, stripping whitespace and skipping blank lines
    (observed_traffic.csv contains empty lines between road sequences)."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            clean = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            if any(clean.values()):
                rows.append(clean)
    return rows


def incident_from_row(i: dict) -> Incident:
    """CSV row or generator dict (same column names) -> Incident."""
    return Incident(id=str(i["incident_id"]), location=str(i["location"]), priority=str(i["priority"]),
                    deadline=float(i["deadline"]), capability=str(i["required_capability"]),
                    timestamp=float(i["timestamp"]), duration=float(i["time_required"]))


def load_graph(path: Path) -> Graph:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in data["nodes"]}
    roads, adj = {}, defaultdict(list)
    for r in data["roads"]:
        road = Road(r["from"], r["to"], float(r["distance"]), float(r["speed"]), r["road_type"])
        roads[(road.frm, road.to)] = road
        adj[road.frm].append(road.to)
    return Graph(nodes, roads, dict(adj))


def load_scenario(folder) -> Scenario:
    folder = Path(folder)
    graph = load_graph(folder / "city_graph.json")

    shifts = defaultdict(list)
    if (folder / "shifts.csv").exists():
        for row in _read_csv(folder / "shifts.csv"):
            shifts[row["responder_id"]].append((float(row["shift_start"]), float(row["shift_end"])))

    responders = []
    for r in _read_csv(folder / "responders.csv"):
        busy = r["availability"].lower() == "busy"
        responders.append(Responder(
            id=r["responder_id"], type=r["type"], location=r["start_location"],
            capabilities=frozenset(c.strip() for c in r["capabilities"].split(";") if c.strip()),
            available_at=float(r["time_until_available"] or 0) if busy else 0.0,
            home=r["start_location"], shifts=tuple(sorted(shifts.get(r["responder_id"], []))),
        ))

    # Assignment 2: the city folder has no incidents.csv (incidents are released by the generator)
    rows = _read_csv(folder / "incidents.csv") if (folder / "incidents.csv").exists() else []
    incidents = sorted((incident_from_row(i) for i in rows), key=lambda i: (i.timestamp, i.id))

    reports = [RoadReport(r["from"], r["to"], r["weather"], r["source"], r["reported_status"])
               for r in _read_csv(folder / "road_reports.csv")]

    seqs = defaultdict(list)
    for o in _read_csv(folder / "observed_traffic.csv"):
        seqs[(o["from"], o["to"])].append((int(o["observation_nr"]), o["traffic_observation"]))
    traffic_obs = {k: [obs for _, obs in sorted(v)] for k, v in seqs.items()}

    return Scenario(
        name=folder.name, graph=graph, responders=responders, incidents=incidents,
        reports=reports, traffic_obs=traffic_obs,
        road_cpts=json.loads((folder / "road_probabilities.json").read_text(encoding="utf-8")),
        traffic_cpts=json.loads((folder / "traffic_probabilities.json").read_text(encoding="utf-8")),
    )
