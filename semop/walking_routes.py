"""Provisional point-to-point routing over the published Seoul pedestrian links.

Facilities are represented by their coordinates (apartment/park/hospital points);
entrance data is not used."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


# Same survey-link orientation check as the Seocho graph importer.
ENDPOINT_TOLERANCE_M = 5.0
# A facility's representative point (e.g. the centre of a complex or a park) is joined
# to the nearest pedestrian link by an unverified straight connector of at most this length.
MAX_CONNECTOR_M = 150.0
PROJECT = Transformer.from_crs(4326, 5186, always_xy=True)


def _project_xy(coordinates):
    return np.column_stack(PROJECT.transform(coordinates[:, 0], coordinates[:, 1]))


def _usable_points(rows):
    """Points with finite coordinates. Each row: {"point_id", "lon", "lat"}."""
    usable = []
    for row in rows:
        try:
            lon, lat = float(row["lon"]), float(row["lat"])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(lon) and np.isfinite(lat):
            usable.append(row)
    return usable


@dataclass(frozen=True)
class _Snap:
    facility_id: str
    point_id: str
    edge: int
    offset: float   # metres along the projected source LineString
    connector: float


class _Network:
    """Arrays use the actual LineString vertex order, including reversed source links."""

    def __init__(self, directory, max_connector_m=MAX_CONNECTOR_M):
        self.max_connector_m = float(max_connector_m)
        nodes = pd.read_csv(directory / "walk_nodes.csv", usecols=["node_id", "lon", "lat"],
                            dtype={"node_id": str}).set_index("node_id")
        if not nodes.index.is_unique:
            raise ValueError("보행망 자료에 중복된 노드 ID가 있습니다.")
        nx, ny = PROJECT.transform(nodes.lon.to_numpy(), nodes.lat.to_numpy())
        self.node_count = len(nodes)
        chunks = []
        columns = ["edge_id", "start_node_id", "end_node_id", "walkable", "is_crossing",
                   "graph_input_status", "geometry_wkt_wgs84"]
        for frame in pd.read_csv(directory / "walk_edges.csv", usecols=columns, dtype=str,
                                 keep_default_na=False, chunksize=50_000):
            frame = frame[(frame.walkable == "1") & (frame.graph_input_status == "endpoints_present")]
            start = nodes.index.get_indexer(frame.start_node_id)
            end = nodes.index.get_indexer(frame.end_node_id)
            present = (start >= 0) & (end >= 0)
            frame, start, end = frame[present], start[present], end[present]
            lines = shapely.from_wkt(frame.geometry_wkt_wgs84.to_numpy(), on_invalid="ignore")
            lines = shapely.transform(lines, _project_xy)
            first = shapely.get_point(lines, 0)
            last = shapely.get_point(lines, -1)
            x1, y1 = shapely.get_x(first), shapely.get_y(first)
            x2, y2 = shapely.get_x(last), shapely.get_y(last)

            def aligned(a, b):
                return ((np.hypot(x1 - nx[a], y1 - ny[a]) <= ENDPOINT_TOLERANCE_M)
                        & (np.hypot(x2 - nx[b], y2 - ny[b]) <= ENDPOINT_TOLERANCE_M))

            forward, reverse = aligned(start, end), aligned(end, start)
            lengths = shapely.length(lines)
            keep = (forward ^ reverse) & np.isfinite(lengths) & (lengths > 0)
            flags = frame.is_crossing.map({"0": 0, "1": 1}).fillna(-1).to_numpy(dtype=np.int8)
            chunks.append((frame.edge_id.to_numpy()[keep], lines[keep], lengths[keep], flags[keep],
                           np.where(forward, start, end)[keep], np.where(forward, end, start)[keep]))
        self.ids, self.lines, self.lengths, self.flags, self.starts, self.ends = (
            np.concatenate(arrays) for arrays in zip(*chunks)
        )
        self.tree = shapely.STRtree(self.lines)

    def snap(self, facility, row, avoid_crossings):
        lon, lat = float(row["lon"]), float(row["lat"])
        point = shapely.Point(*PROJECT.transform(lon, lat))
        edges, distances = self.tree.query_nearest(point, max_distance=self.max_connector_m,
                                                  return_distance=True)
        # Keep the nearest verified link (including exact ties). Searching further
        # when it is a crossing could silently jump the road via a straight connector.
        eligible = [int(e) for e in edges if not avoid_crossings or self.flags[e] == 0]
        if not eligible:
            return None
        snaps = []
        locations = set()
        for edge in sorted(eligible, key=lambda e: self.ids[e]):
            offset = float(shapely.line_locate_point(self.lines[edge], point))
            length = self.lengths[edge]
            if offset <= 1e-6:
                offset = 0.0
                locations.add(("node", self.starts[edge]))
            elif length - offset <= 1e-6:
                offset = length
                locations.add(("node", self.ends[edge]))
            else:
                locations.add(("link", edge))
            snaps.append(_Snap(facility, str(row["point_id"]), edge, offset, float(distances.min())))
        # Intersecting lines can lie at different levels. A shared point is a
        # connection only when the nearest links agree on the same graph node.
        return snaps[0] if len(locations) == 1 else None


def _shortest_routes(graph, origins, destinations, avoid_crossings):
    """Split links at all snapped points once, then search back from all destinations.

    Each original link also has a distinct midpoint vertex so that parallel links
    retain their identity in the sparse matrix and reconstructed evidence paths.
    """
    n = graph.node_count
    m = len(graph.ids)
    offsets = defaultdict(set)
    for snap in origins + destinations:
        offsets[snap.edge].add(snap.offset)
    vertices = {}
    split_edges = []
    split_starts, split_ends, split_lengths, extra_edge = [], [], [], []
    for e, positions in offsets.items():
        midpoint, length = graph.lengths[e] / 2, graph.lengths[e]
        points = {0.0: graph.starts[e], midpoint: n + e, length: graph.ends[e]}
        for pos in sorted(positions):
            if pos not in points:
                points[pos] = n + m + len(extra_edge)
                extra_edge.append(e)
            vertices[e, pos] = points[pos]
        if len(points) == 3:
            continue
        split_edges.append(e)
        ordered = sorted(points.items())
        for (p, a), (q, b) in zip(ordered, ordered[1:]):
            split_starts.append(a)
            split_ends.append(b)
            split_lengths.append(q - p)

    eligible = (graph.flags == 0) if avoid_crossings else np.ones(m, dtype=bool)
    eligible[split_edges] = False
    regular = np.flatnonzero(eligible)
    midpoints = n + regular
    left = np.concatenate((graph.starts[regular], midpoints, np.asarray(split_starts, dtype=int)))
    right = np.concatenate((midpoints, graph.ends[regular], np.asarray(split_ends, dtype=int)))
    half = graph.lengths[regular] / 2
    weights = np.concatenate((half, half, split_lengths))

    # A single directed seed connects to every destination with its actual
    # straight-line connector cost. Choose the cheapest seed per shared vertex.
    dest_at = {}
    for snap in sorted(destinations, key=lambda s: (s.connector, s.facility_id, s.point_id)):
        dest_at.setdefault(vertices[snap.edge, snap.offset], snap)
    seed = n + m + len(extra_edge)
    dest_vertices = np.fromiter(dest_at, dtype=int)
    rows = np.concatenate((left, right, np.full(len(dest_at), seed)))
    cols = np.concatenate((right, left, dest_vertices))
    weights = np.concatenate((weights, weights, [s.connector for s in dest_at.values()]))
    matrix = csr_matrix((weights, (rows, cols)), shape=(seed + 1, seed + 1))
    costs, predecessor = dijkstra(matrix, directed=True, indices=seed, return_predecessors=True)

    best = {}
    for origin in origins:
        vertex = vertices[origin.edge, origin.offset]
        total = float(costs[vertex] + origin.connector)
        candidate = (total, origin.point_id)
        if np.isfinite(total) and (origin.facility_id not in best or candidate < best[origin.facility_id][0]):
            best[origin.facility_id] = (candidate, origin, vertex)

    results = {}
    for facility, ((total, _), origin, vertex) in best.items():
        path = []
        while predecessor[vertex] != seed:
            previous = predecessor[vertex]
            # Every positive segment touches its link's midpoint or split vertex.
            on_edge = vertex if vertex >= n else previous
            edge = on_edge - n if on_edge < n + m else extra_edge[on_edge - n - m]
            if not path or path[-1] != edge:
                path.append(edge)
            vertex = previous
        dest = dest_at[vertex]
        distance = max(0.0, total - origin.connector - dest.connector)
        results[facility] = {
            "status": "provisional_path", "reason": None, "destination_id": dest.facility_id,
            "origin_point_id": origin.point_id, "destination_point_id": dest.point_id,
            "graph_distance_m": distance, "connector_origin_m": origin.connector,
            "connector_destination_m": dest.connector, "approx_total_m": total,
            "mapped_crossing_count": sum(1 for e in path if graph.flags[e] == 1),
            "unknown_crossing_count": sum(1 for e in path if graph.flags[e] == -1),
            "edge_ids": [str(graph.ids[e]) for e in path],
            "direction_policy": "unknown_assumed_bidirectional",
            "connector_status": "unverified_straight_line", "source_id": "OA-21208",
        }
    return results


class WalkingRouter:
    """Route between facility points over the Seoul network. No database or web service."""

    def __init__(self, walking_dir, max_connector_m=MAX_CONNECTOR_M):
        self.walking_dir = Path(walking_dir)
        self.max_connector_m = max_connector_m

    @cached_property
    def _graph(self):
        return _Network(self.walking_dir, self.max_connector_m)

    def routes_to(self, origins, destinations, *, avoid_crossings=False):
        """Return each origin's shortest provisional route to any supplied destination.

        Both mappings are keyed by facility ID with lists of {"point_id", "lon", "lat"} rows.
        A missing result is reported as unknown, including incomplete coverage.
        """
        results = {}

        def prepare(groups):
            available, failures = {}, {}
            for facility, points in groups.items():
                usable = _usable_points(points)
                if usable:
                    available[facility] = usable
                else:
                    failures[facility] = "missing_point"
            return available, failures

        def snaps(available, failures):
            found = []
            for facility, rows in available.items():
                matches = [self._graph.snap(facility, row, avoid_crossings) for row in rows]
                found.extend(s for s in matches if s is not None)
                if not any(matches):
                    failures[facility] = "no_eligible_network_snap"
            return found

        origin_rows, origin_failures = prepare(origins)
        dest_rows, dest_failures = prepare(destinations)
        if origin_rows and dest_rows:
            origin_snaps = snaps(origin_rows, origin_failures)
            dest_snaps = snaps(dest_rows, dest_failures)
            if origin_snaps and dest_snaps:
                results = _shortest_routes(self._graph, origin_snaps, dest_snaps, avoid_crossings)
        dest_reason = None
        if not destinations:
            dest_reason = "missing_point"
        elif len(dest_failures) == len(destinations):
            reasons = set(dest_failures.values())
            dest_reason = next(iter(reasons)) if len(reasons) == 1 else "no_eligible_point"
        for facility in origins:
            if facility in results:
                continue
            reason = "no_connected_path_under_policy"
            if facility in origin_failures:
                reason = "origin_" + origin_failures[facility]
            elif dest_reason:
                reason = "destination_" + dest_reason
            results[facility] = {"status": "unknown", "reason": reason}
        return results
