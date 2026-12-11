"""Assignment 2: all-pairs travel times on the fixed city.

In Assignment 1 every route was an A* query between two nodes. Assignment 2 has ~400 incidents per day,
repositioning moves and hundreds of simulated training days, so we need thousands of travel-time
lookups per simulated day. The road beliefs (Bayes + HMM) are computed once at t=0 and never change,
so the shortest routes never change either. We therefore precompute them once:

    for every source node: one uniform-cost search (Dijkstra = A* with h = 0) to ALL nodes.

Why Dijkstra and not A* here? A* is the better choice for ONE start-goal pair (the heuristic focuses
the search on the goal). Here we want routes to every goal, and then the heuristic cannot help: a
one-to-all search has to settle every node anyway. 150 searches over 558 roads take well under a
second. A test checks that the table equals A* (ers/search.py) on sampled pairs.

Two numbers per pair, same as Assignment 1:
  * cost : the planning cost (expected time with the (1 + risk_weight * P(Blocked)) penalty);
           used to CHOOSE the route
  * time : expected travel time of that route WITHOUT the penalty; used as the arrival time
Roads with P(Blocked) > block_threshold are excluded (cost = inf), exactly as in Assignment 1.
"""
from __future__ import annotations

import heapq
import itertools
import math


class TravelTimes:
    def __init__(self, graph, cost_fn, time_fn):
        self.graph = graph
        self.nodes = sorted(graph.nodes)
        self._time = {}      # (u, v) -> expected seconds along the chosen route
        self._cost = {}      # (u, v) -> planning cost
        self._parent = {}    # source -> {node: predecessor}
        for src in self.nodes:
            self._search(src, cost_fn, time_fn)

    def _search(self, src, cost_fn, time_fn):
        counter = itertools.count()
        dist, tim, parent = {src: 0.0}, {src: 0.0}, {src: None}
        frontier, closed = [(0.0, next(counter), src)], set()
        while frontier:
            d, _, u = heapq.heappop(frontier)
            if u in closed:
                continue
            closed.add(u)
            for v in self.graph.neighbours(u):
                step = cost_fn(u, v)
                if math.isinf(step) or v in closed:
                    continue
                nd = d + step
                if nd < dist.get(v, math.inf) - 1e-12:
                    dist[v], tim[v], parent[v] = nd, tim[u] + time_fn(u, v), u
                    heapq.heappush(frontier, (nd, next(counter), v))
        for v in closed:
            self._cost[(src, v)] = dist[v]
            self._time[(src, v)] = tim[v]
        self._parent[src] = parent

    def time(self, u: str, v: str) -> float:
        """Expected travel time u -> v in seconds (inf if unreachable)."""
        return self._time.get((u, v), math.inf)

    def cost(self, u: str, v: str) -> float:
        return self._cost.get((u, v), math.inf)

    def path(self, u: str, v: str):
        """Node list of the chosen route, or None if unreachable."""
        if (u, v) not in self._time:
            return None
        parent, out, node = self._parent[u], [], v
        while node is not None:
            out.append(node)
            node = parent[node]
        return out[::-1]

    def reachable_share(self) -> float:
        n = len(self.nodes)
        return len(self._time) / (n * n)
