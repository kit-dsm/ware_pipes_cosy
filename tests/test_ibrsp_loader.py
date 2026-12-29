"""The loader of the Kris instances keeps the distances of the file."""

import networkx as nx
import pytest

from ware_ops_pipes.data_loaders import IBRSPLoader

AISLES = range(3)
HEADER = """//NbLocations
{n}
//NbProducts
{n_products}
//NbPickers
2
//CapaPicker
4
//TimeToTravelOneDistanceUnit
3
//SetupTime
5400
//PickTime
300
//Products
//Idx Location Size
"""


def _write_instance(path, aisles_with_products):
    """Three aisles with two blocks. Intersections are 24 to the right of their aisle."""
    vertices = {0: (0, 0, "depot")}
    for aisle in aisles_with_products:
        for y in (15, 25):
            vertices[len(vertices)] = (48 * aisle, y, "product")
    n_products = len(vertices) - 1
    for aisle in AISLES:
        for y in (10, 20, 30):
            vertices[len(vertices)] = (48 * aisle + 24, y, "intersection")
    vertices[len(vertices)] = (0, 0, "depot")
    end = len(vertices) - 1

    graph = nx.Graph()
    at = {(x // 48, y): i for i, (x, y, kind) in vertices.items() if kind != "depot"}
    for aisle in AISLES:
        ys = sorted(y for a, y in at if a == aisle)
        for a, b in zip(ys, ys[1:]):
            graph.add_edge(at[aisle, a], at[aisle, b], weight=b - a)
        for y in (10, 20, 30):
            if aisle + 1 in AISLES:
                graph.add_edge(at[aisle, y], at[aisle + 1, y], weight=48)
    graph.add_edge(0, at[0, 10], weight=10)
    graph.add_edge(at[0, 10], end, weight=10)
    distances = {(a, b): d for a, row in nx.all_pairs_dijkstra_path_length(graph)
                 for b, d in row.items()}
    distances[0, end] = distances[end, 0] = 0

    lines = [HEADER.format(n=end, n_products=n_products).rstrip()]
    lines += [f"{i} {i} 1" for i in range(1, n_products + 1)]
    lines += ["//Orders", "//NbOrders", "1", "//Idx DueDate TardinessPenalty NbProdInOrder",
              "1 54000 0 1 1 1", "//Graph", "//NbVerticesIntersections", "9",
              "//DepartingDepot", "0", "//ArrivalDepot", str(end), "//Arcs", "//Start End Distance"]
    lines += [f"{a} {b} {d['weight']}" for a, b, d in graph.edges(data=True)]
    lines += ["//LocStart LocEnd ShortestPath"]
    lines += [f"{a} {b} {d}" for (a, b), d in distances.items()]
    lines += ["//Location coordinates LocationName", "//Loc x y"]
    lines += [f'{i} {x} {y} "{kind}"' for i, (x, y, kind) in vertices.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return distances


@pytest.mark.parametrize("aisles_with_products", [(0, 1, 2), (0, 2), (0, 1), (1, 2), (2,)])
def test_every_distance_is_the_one_in_the_file(tmp_path, aisles_with_products):
    path = tmp_path / "instance.txt"
    expected = _write_instance(path, aisles_with_products)
    loader = IBRSPLoader(tmp_path)
    parsed = loader.parse_instance(path)
    matrix = loader.build_layout(parsed).layout_network.distance_matrix
    position = {i: (x, y) for i, (x, y, _) in parsed["vertices_coords"].items()}
    loaded = {(a, b): matrix.at[position[a], position[b]] for a, b in expected}
    assert loaded == expected


def test_incomplete_files_raise_an_error(tmp_path):
    path = tmp_path / "instance.txt"
    _write_instance(path, AISLES)
    lines = path.read_text(encoding="utf-8").splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("//Products"))
    for i in range(first, len(lines)):
        path.write_text("\n".join(lines[:i]), encoding="utf-8")
        with pytest.raises(ValueError):
            IBRSPLoader(tmp_path).load(path)
