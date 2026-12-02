import csv

import pytest
from pyproj import Transformer

from semop.walking_routes import WalkingRouter


TO_WGS = Transformer.from_crs(5186, 4326, always_xy=True)


def xy(x, y=0):
    return TO_WGS.transform(200000 + x, 550000 + y)


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def make_router(directory, nodes, edges):
    write_csv(directory / "walk_nodes.csv", ["node_id", "lon", "lat"],
              [(name, *xy(*point)) for name, point in nodes.items()])
    rows = []
    for edge_id, start, end, geometry, crossing in edges:
        coordinates = ", ".join(f"{lon} {lat}" for lon, lat in (xy(*p) for p in geometry))
        rows.append((edge_id, start, end, "1", crossing, "endpoints_present", f"LINESTRING ({coordinates})"))
    write_csv(directory / "walk_edges.csv",
              ["edge_id", "start_node_id", "end_node_id", "walkable", "is_crossing",
               "graph_input_status", "geometry_wkt_wgs84"], rows)
    return WalkingRouter(directory, max_connector_m=50)


def point(name, x, y=0):
    lon, lat = xy(x, y)
    return dict(point_id=name, lon=lon, lat=lat)


@pytest.fixture
def router(tmp_path):
    return make_router(tmp_path, {"a": (0, 0), "b": (100, 0), "c": (200, 0), "d": (300, 0)}, [
        ("ab", "a", "b", [(100, 0), (0, 0)], "0"),  # reversed geometry
        ("bc", "b", "c", [(100, 0), (200, 0)], "1"),
        ("cd", "c", "d", [(200, 0), (300, 0)], ""),  # source flag unknown
    ])


def test_nearest_destination_uses_total_and_partial_links(router):
    origins = {"apt": [point("open", 20, 3)]}
    destinations = {"far": [point("F", 90)], "A": [point("A1", 70, 12)], "B": [point("B1", 75)]}
    route = router.routes_to(origins, destinations)["apt"]
    assert (route["destination_id"], route["origin_point_id"]) == ("B", "open")
    assert (route["status"], route["edge_ids"]) == ("provisional_path", ["ab"])
    assert route["graph_distance_m"] == pytest.approx(55, abs=.01)
    assert route["connector_origin_m"] == pytest.approx(3, abs=.01)
    assert route["connector_destination_m"] == pytest.approx(0, abs=.01)
    assert route["approx_total_m"] == pytest.approx(58, abs=.01)


def test_crossings_and_unknown_flags(router):
    origins = {"apt": [point("O", 20)]}
    dests = {"park": [point("D", 280)]}
    route = router.routes_to(origins, dests)["apt"]
    assert route["edge_ids"] == ["ab", "bc", "cd"]
    assert route["mapped_crossing_count"] == route["unknown_crossing_count"] == 1
    assert route["graph_distance_m"] == pytest.approx(260, abs=.01)
    avoided = router.routes_to(origins, dests, avoid_crossings=True)["apt"]
    assert avoided["reason"] == "destination_no_eligible_network_snap"


def test_disconnected_under_crossing_policy(tmp_path):
    nodes = {str(i): (i * 100, 0) for i in range(4)}
    router = make_router(tmp_path, nodes, [
        (f"e{i}", str(i), str(i + 1), [nodes[str(i)], nodes[str(i + 1)]], str(int(i == 1)))
        for i in range(3)
    ])
    result = router.routes_to({"a": [point("p", 10)]}, {"b": [point("q", 290)]}, avoid_crossings=True)
    assert result["a"] == {"status": "unknown", "reason": "no_connected_path_under_policy"}


def test_excludes_conflicting_endpoints_and_far_connectors(tmp_path):
    router = make_router(tmp_path, {"a": (0, 0), "b": (100, 0), "c": (250, 0)}, [
        ("ok", "a", "b", [(0, 0), (100, 0)], "0"),
        ("conflict", "b", "c", [(100, 0), (280, 0)], "0"),
        ("missing", "b", "absent", [(100, 0), (200, 0)], "0"),
    ])
    result = router.routes_to({"a": [point("p", 10)]}, {"b": [point("q", 190)]})
    assert result["a"]["reason"] == "destination_no_eligible_network_snap"


def test_points_without_coordinates_are_unknown(tmp_path):
    # No graph is required when either endpoint lacks a usable point.
    router = WalkingRouter(tmp_path)
    origins = {"none": [], "nan": [dict(point_id="x", lon=float("nan"), lat=37.5)]}
    result = router.routes_to(origins, {"park": []})
    assert {k: v["reason"] for k, v in result.items()} == {
        "none": "origin_missing_point", "nan": "origin_missing_point",
    }


def test_multiple_origins_shared_seed_and_vertex_costs(router):
    dest = {"nearby": [point("long-connector", 100, 20)], "on_link": [point("same-node", 100)]}
    origins = {"A": [point("A1", 0)], "B": [point("B1", 100)], "missing": []}
    result = router.routes_to(origins, dest)
    assert result["A"]["destination_id"] == "on_link"
    assert result["B"]["approx_total_m"] == pytest.approx(0, abs=.001)
    assert result["missing"]["status"] == "unknown"


def test_overlapping_unconnected_links_do_not_create_a_connection(tmp_path):
    nodes = {"a": (0, 0), "b": (100, 0), "c": (0, 0), "d": (100, 0)}
    router = make_router(tmp_path, nodes, [
        ("e1", "a", "b", [(0, 0), (100, 0)], "0"),
        ("e2", "c", "d", [(0, 0), (100, 0)], "0"),
    ])
    result = router.routes_to({"A": [point("entry", 50)]}, {"B": [point("door", 100)]})
    assert result["A"] == {"status": "unknown", "reason": "origin_no_eligible_network_snap"}
