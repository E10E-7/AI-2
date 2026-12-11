"""Route search: A* over the directed road graph with expected travel-time costs.

Heuristic: h(n) = scale * euclid(n, goal) / max_speed

Why `scale`? A* is only optimal if h never overestimates. Straight-line distance / max speed is a
lower bound on travel time ONLY if every road is at least as long as the straight line between its
end points. The assignment ships a 'city_graph_true_pos.png', which hints that node coordinates are
not always geometrically consistent with road lengths. We therefore compute
    scale = min over roads of  distance / euclid(from, to)
which makes h admissible AND consistent for any graph (proof sketch: every edge cost
>= distance/max_speed >= scale*euclid(u,v)/max_speed, then apply the triangle inequality).
If scale < 1 the coordinates 'lie' and the heuristic is weakened automatically.
"""
from __future__ import annotations

import heapq
import itertools
import math


def astar(graph, start: str, goal: str, cost_fn, heuristic=None):
    """Returns (path, cost, nodes_expanded). path is None if goal unreachable."""
    if start == goal:
        return [start], 0.0, 0
    h = heuristic or (lambda n: 0.0)
    counter = itertools.count()                     # tie-breaker so heap never compares nodes
    frontier = [(h(start), next(counter), start)]
    g = {start: 0.0}
    parent = {start: None}
    closed, expanded = set(), 0
    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node in closed:
            continue                                # stale entry (lazy deletion)
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1], g[goal], expanded
        closed.add(node)
        expanded += 1
        for nxt in graph.neighbours(node):
            step = cost_fn(node, nxt)
            if math.isinf(step) or nxt in closed:
                continue
            new_g = g[node] + step
            if new_g < g.get(nxt, math.inf):
                g[nxt] = new_g
                parent[nxt] = node
                heapq.heappush(frontier, (new_g + h(nxt), next(counter), nxt))
    return None, math.inf, expanded


def dijkstra(graph, start, goal, cost_fn):
    """Uniform-cost search = A* with h = 0. Used as a reference in tests."""
    return astar(graph, start, goal, cost_fn, None)


def heuristic_scale(graph) -> float:
    ratios = [r.distance / graph.euclid(u, v) for (u, v), r in graph.roads.items()
              if graph.euclid(u, v) > 0]
    return min(ratios) if ratios else 0.0


class Router:
    """Caches A* results; road beliefs are fixed during a run (reports are only available at t=0)."""

    def __init__(self, graph, cost_fn):
        self.graph = graph
        self.cost_fn = cost_fn
        self.scale = heuristic_scale(graph)
        self.vmax = graph.max_speed
        self._cache = {}
        self.total_expanded = 0

    def heuristic(self, goal):
        return lambda n: self.scale * self.graph.euclid(n, goal) / self.vmax

    def route(self, start: str, goal: str):
        key = (start, goal)
        if key not in self._cache:
            path, cost, expanded = astar(self.graph, start, goal, self.cost_fn, self.heuristic(goal))
            self.total_expanded += expanded
            self._cache[key] = (path, cost)
        return self._cache[key]
