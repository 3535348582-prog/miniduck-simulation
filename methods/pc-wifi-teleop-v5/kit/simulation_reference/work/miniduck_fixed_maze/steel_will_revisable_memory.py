"""Persistent road evidence from observed positions and twice-confirmed barriers."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from five_junction_maze import edge_id
from steel_will_learned_edges_probe import memory_from


def graph_key(network):
    data = [network["nodes"], sorted(edge_id(e["a"], e["b"]) for e in network["edges"])]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def crossed_edges(network, path):
    # A successful traversal needs a physical visit to both adjacent landmarks.
    names = list(network["nodes"])
    points = np.asarray([network["nodes"][name] for name in names])
    edges = {edge_id(e["a"], e["b"]) for e in network["edges"]}
    visits = []
    for start in range(0, len(path), 512):
        dist = np.linalg.norm(path[start:start+512, None, 1:3] - points[None, :, :], axis=2)
        closest = np.argmin(dist, axis=1)
        for j in np.where(dist[np.arange(len(closest)), closest] <= .16)[0]:
            name = names[closest[j]]
            if not visits or visits[-1][0] != name:
                visits.append((name, float(path[start+j, 0])))
    return [(edge_id(a, b), t) for (a, _), (b, t) in zip(visits, visits[1:]) if edge_id(a,b) in edges]


def encode(edges):
    return [list(e) for e in sorted(edges)]


class RoadMemory:
    def __init__(self, network):
        self.graph_key = graph_key(network)
        self.neighbors = {node: set() for node in network["nodes"]}
        for e in network["edges"]:
            a, b = e["a"], e["b"]
            self.neighbors[a].add(b)
            self.neighbors[b].add(a)
        self.walls = set()
        self.open = set()
        self.pit_delays = {}
        self.trips_completed = 0
        self.receipts = {}
        self.history = {}  # edge -> (last signed observation, trip ordinal, same-observation streak)
        self.legacy_snapshot = False

    def store(self, path):
        record = dict(schema=2, network=self.graph_key, walls=encode(self.walls),
                      traversed=encode(self.open), pit_delays=[[*e,s] for e,s in sorted(self.pit_delays.items())],
                      trips_completed=self.trips_completed, receipts=self.receipts, legacy_snapshot=self.legacy_snapshot,
                      edge_history=[[*e,*v] for e,v in sorted(self.history.items())])
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            json.dump(record, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, path)

    @classmethod
    def load(cls, network, path):
        self = cls(network)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["schema"] not in (1, 2) or self.graph_key != data["network"]:
            raise ValueError("Expected the same known road network")
        self.walls = {edge_id(*v) for v in data["walls"]}
        self.open = {edge_id(*v) for v in data["traversed"]}
        self.pit_delays = {edge_id(a,b):s for a,b,s in data["pit_delays"]}
        if data["schema"] == 1:
            # Legacy files collapse all visits. Carry over one initial snapshot;
            # counts and dates from older visits cannot be reconstructed.
            self.legacy_snapshot = True
            self.trips_completed = int(bool(self.walls or self.open or self.pit_delays))
            self.history = {e: (1 if e in self.walls else -1, 1, 1) for e in self.open | self.walls}
        else:
            self.trips_completed = data["trips_completed"]
            self.receipts = data["receipts"]
            self.legacy_snapshot = data["legacy_snapshot"]
            self.history = {edge_id(a,b):(sign,trip,count) for a,b,sign,trip,count in data["edge_history"]}
        return self

    def observe_log(self, graph, events, path, visit_id=None):
        """Commit one visit, once. Supply the run ID for physically distinct identical replays."""
        if graph_key(graph) != self.graph_key:
            raise ValueError("Cannot ingest observations from a different road network")
        fingerprint=hashlib.sha256(np.ascontiguousarray(path).tobytes())
        fingerprint.update(json.dumps(events, sort_keys=True, separators=(",",":")).encode())
        digest=fingerprint.hexdigest()
        visit_id = str(visit_id) if visit_id is not None else digest
        if visit_id in self.receipts:
            if self.receipts[visit_id] != digest:
                raise ValueError("Conflicting evidence for an already committed visit")
            return
        # Resolve the latest physical observation if this road has changed.
        evidence = [(t, edge, True) for edge, t in crossed_edges(graph, path)]
        for event in events:
            if event["event"] == "blocked_connector" and event["scans"] >= 2:
                evidence.append((event["time_s"], edge_id(*event["edge"]), False))
            elif event["event"] == "reconsider_local_memory":
                self.walls.difference_update(edge_id(*e) for e in event["uncertain"])
        trip = self.trips_completed + 1
        for _, edge, passed in sorted(evidence):
            sign = -1 if passed else 1
            last, seen, count = self.history.get(edge, (0, 0, 0))
            count = (count + int(seen != trip)) if sign == last else 1
            self.history[edge] = (sign,trip,count)
            if passed:
                self.open.add(edge)
                self.walls.discard(edge)
            else:
                self.walls.add(edge)
                self.open.discard(edge)
        # A partial trip may finish before retreating from the last pit.
        last_return = max((i for i,e in enumerate(events) if e["event"]=="returned_to_local_junction"), default=-1)
        _, delays = memory_from(events[:last_return+1])
        self.pit_delays.update(delays)
        self.trips_completed = trip
        self.receipts[visit_id] = digest

    def feature_inputs(self, edges, current=None):
        """Historical features at the next visit; current contains only observations made this visit."""
        current = current or {}
        rows = [self.history.get(edge_id(*e), (0,0,0)) for e in edges]
        return dict(last=[sign for sign,_,_ in rows],
                    age=[self.trips_completed+1-seen if seen else 0 for _,seen,_ in rows],
                    confirmations=[count for _,_,count in rows],
                    observations=[current.get(edge_id(*e),0) for e in edges])

    def parallel_choice(self, edge, other):
        # Alternatives in the same local fork share an upstream and downstream connection.
        if set(edge) & set(other):
            return False
        a, b = edge
        for c, d in (other, other[::-1]):
            if self.neighbors[a] & self.neighbors[c] and self.neighbors[b] & self.neighbors[d]:
                return True
        return False

    def pilot(self, standard, adaptive):
        memory = self
        class Pilot(standard):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.closed.update(memory.walls)
                self.confirmed_now = set()

            def event(self, name, t, pose, **details):
                super().event(name, t, pose, **details)
                if name != "blocked_connector" or details["scans"] < 2:
                    return
                observed = edge_id(*details["edge"])
                self.confirmed_now.add(observed)
                if adaptive and observed in memory.open:
                    uncertain = {edge for edge in memory.walls - self.confirmed_now
                                 if memory.parallel_choice(observed, edge)}
                    self.closed.difference_update(uncertain)
                    memory.walls.difference_update(uncertain)
                    super().event("reconsider_local_memory", t, pose, blocked=list(observed),
                                  uncertain=encode(uncertain))
                memory.walls.add(observed)
                memory.open.discard(observed)
        return Pilot
