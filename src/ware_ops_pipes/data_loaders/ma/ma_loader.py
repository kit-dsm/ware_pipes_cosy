"""Loader for the instances of Ma, de Koster, Roy and Wu (EJOR 2026).

Z. Ma, R. de Koster, D. Roy, G. Wu: Multi-objective performance optimization
for picker-to-parts order picking with heterogeneous pickers, scattered
storage, and order line splitting. European Journal of Operational Research,
https://doi.org/10.1016/j.ejor.2026.06.018. Data:
https://github.com/mzq11302/Multiobj_pick-to-parts_Optimiz_EJOR

A scenario folder (e.g. ``locations=5,orders=10,SKUs=10``) holds

* ``Distance.xlsx``: distances in metres between storage locations
  ``1..L``; row and column ``L+1`` is the depot,
* ``O1-order_1_sku-Convert*.mat``: per order the SKUs and units demanded,
* ``O2-rack_for_1_sku.mat``: per location the SKUs and units in stock,
* ``orderDuedate.xlsx``: due time of every order in seconds.

Instances of a scenario differ in the number of batches and pickers. The
archive marks each by a ``<batches>_<pickers>_optimal_solution`` folder with
the authors' best solutions; such a folder is the instance path here.

The archive leaves out picker speeds and the batch setup time. The values
below are recovered from the paper: with them, the released solutions give
the published objective values (Tables H.1 to H.4, K.1 to K.4), e.g. 919.00
(total picking time), 510.43 (makespan), 1568.43 (tardiness) and 3044.43
(their sum) for the unit-demand instance with 5 locations, 15 orders,
5 batches and 2 pickers. An instance with ``p`` pickers uses the first ``p``.

Layout (Section 5, Appendix A): one block of parallel aisles with cross
aisles at the front and back. The archive gives only the distance matrix, but
it is exactly that of the following geometry, which the loader rebuilds and
checks against the matrix:

* ``L / 5`` rack faces side by side, 5 slots each, 1 m apart. Faces
  alternate across racks (1 m deep) and aisles (2 m wide): the two outer
  aisles have one face, inner aisles a face on each side. Locations are
  numbered slot row by slot row, so location ``i`` is slot
  ``(i - 1) // faces + 1`` of face ``(i - 1) % faces + 1``.
* Cross aisles run 0.5 m beyond the first and last slot. Changing aisles goes
  round the rack ends; crossing between the two faces of an aisle costs 2 m
  at any slot.
* The depot lies 4.5 m in front of the first face's front cross aisle, 5 m
  from location 1.

Model (Section 3): a batch holds at most ``C`` orders, the cart capacity,
with ``N_batch = ceil(N_orders / C)`` prescribed, so ``C`` follows from the
batch count. Picker ``p`` needs ``t_setup + units * t_p + distance / v_p`` for
a batch. Stock per location is finite and shared by all orders. All orders
are known at time zero.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.sparse.csgraph import floyd_warshall

from ware_ops_algos.domain_models import (
    Article, ArticleType, Articles, DimensionType, LayoutData, LayoutNetwork, LayoutType,
    Location, Order, OrderPosition, OrderType, OrdersDomain, PickCart, Resource, Resources,
    ResourceType, StorageLocations, StorageType, WarehouseInfo, WarehouseInfoType,
)
from ware_ops_algos.domain_models.base_domain import BaseWarehouseDomain

from ware_ops_pipes.data_loaders.base_data_loader import DataLoader

# (travel speed in m/s, pick time in s/unit) of pickers 1 to 5.
PICKER_PROFILES = ((0.5, 10.0), (0.7, 9.0), (0.6, 8.0), (0.9, 11.0), (0.8, 12.0))
SETUP_SECONDS = 120.0

_INSTANCE_DIR = re.compile(r"^(?P<batches>\d+)_(?P<pickers>\d+)_optimal_solution$")
_SCENARIO_DIR = re.compile(r"locations=(?P<l>\d+),orders=(?P<o>\d+),SKUs?=(?P<s>\d+)")
DEPOT = (0, 0)
SLOTS_PER_FACE = 5
SLOT_SPACING = 1.0
CROSS_AISLE_OFFSET = 0.5     # from the first/last slot to the cross aisle
RACK_DEPTH = 1.0
AISLE_WIDTH = 2.0            # between the two faces of an aisle
DEPOT_DISTANCE = 4.5         # from the depot to the first face's front cross aisle


@dataclass(frozen=True)
class MaInstance:
    """One instance as stored in the archive; ids are the archive's 1-based ids."""
    scenario_dir: Path
    batch_count: int
    picker_count: int
    orders: tuple[dict[int, int], ...]      # order -> {sku: units}
    stock: tuple[dict[int, int], ...]       # location -> {sku: units}
    due_dates: tuple[float, ...]
    distances: np.ndarray                   # locations 1..L, then the depot

    @property
    def cart_capacity(self) -> int:
        return math.ceil(len(self.orders) / self.batch_count)

    @property
    def n_faces(self) -> int:
        return len(self.stock) // SLOTS_PER_FACE

    @property
    def unit_demand(self) -> bool:
        return all(units == 1 for order in self.orders for units in order.values())


def location_node(location: int, n_faces: int) -> tuple[int, int]:
    """Node ``(face, slot)`` of archive location ``location`` (1-based)."""
    return (location - 1) % n_faces + 1, (location - 1) // n_faces + 1


def _shares_aisle(face: int) -> bool:
    """Whether ``face`` and ``face + 1`` face the same aisle (else a rack is between)."""
    return face % 2 == 0


def ladder_graph(n_faces: int) -> nx.Graph:
    """Faces as lanes of nodes ``(face, slot)``; slot 0 and ``SLOTS_PER_FACE + 1``
    are the front and back cross aisles; the depot is ``DEPOT``."""
    top = SLOTS_PER_FACE + 1
    graph = nx.Graph()
    graph.add_node(DEPOT)
    for face in range(1, n_faces + 1):
        graph.add_nodes_from((face, slot) for slot in range(top + 1))
        for slot in range(1, SLOTS_PER_FACE):
            graph.add_edge((face, slot), (face, slot + 1), weight=SLOT_SPACING)
        graph.add_edge((face, 0), (face, 1), weight=CROSS_AISLE_OFFSET)
        graph.add_edge((face, SLOTS_PER_FACE), (face, top), weight=CROSS_AISLE_OFFSET)
        if face < n_faces:
            gap = AISLE_WIDTH if _shares_aisle(face) else RACK_DEPTH
            for slot in (0, top):
                graph.add_edge((face, slot), (face + 1, slot), weight=gap)
            if _shares_aisle(face):
                for slot in range(1, SLOTS_PER_FACE + 1):
                    graph.add_edge((face, slot), (face + 1, slot), weight=AISLE_WIDTH)
    graph.add_edge(DEPOT, (1, 0), weight=DEPOT_DISTANCE)
    return graph


def ma_instances(directory: str | Path) -> list[tuple[str, list[Path]]]:
    """``(name, [instance folder])`` for every released instance below ``directory``.

    Names read like ``unit_L5_O10_S10_B5_P2``.
    """
    instances = []
    for folder in sorted(Path(directory).resolve().rglob("*_optimal_solution")):
        instance = _INSTANCE_DIR.match(folder.name)
        scenario = _SCENARIO_DIR.search(folder.parent.name)
        if not folder.is_dir() or instance is None or scenario is None:
            continue
        demand = folder.parent.parent.name.split("_")[0].lower()
        name = (f"{demand}_L{scenario['l']}_O{scenario['o']}_S{scenario['s']}"
                f"_B{instance['batches']}_P{instance['pickers']}")
        instances.append((name, [folder]))
    return instances


def _ids(value) -> list[int]:
    return [int(item) for item in np.atleast_1d(value).reshape(-1)]


def _quantities(ids, amounts) -> dict[int, int]:
    result: dict[int, int] = {}
    for sku, units in zip(_ids(ids), _ids(amounts), strict=True):
        result[sku] = result.get(sku, 0) + units
    return result


def _sheet(path: Path) -> np.ndarray:
    return np.ascontiguousarray(
        pd.read_excel(path, header=None, engine="openpyxl").to_numpy(dtype=float))


def _order_file(scenario_dir: Path) -> Path:
    files = sorted(scenario_dir.glob("O1-order_1_sku-Convert*.mat"))
    if len(files) != 1:
        raise ValueError(f"Expected one order file in {scenario_dir}, found {len(files)}")
    return files[0]


class MaLoader(DataLoader):
    cache_version = "aisle-layout"

    def __init__(self, instances_dir: str | Path,
                 picker_profiles: tuple[tuple[float, float], ...] = PICKER_PROFILES,
                 setup_seconds: float = SETUP_SECONDS):
        super().__init__(instances_dir)
        self.picker_profiles = tuple(tuple(map(float, profile)) for profile in picker_profiles)
        self.setup_seconds = float(setup_seconds)

    def pipeline_loader_kwargs(self) -> dict:
        return {"picker_profiles": [list(profile) for profile in self.picker_profiles],
                "setup_seconds": self.setup_seconds}

    def source_files(self, instance_path: str | Path) -> list[Path]:
        scenario_dir = self._resolve(instance_path).parent
        return [scenario_dir / "Distance.xlsx", _order_file(scenario_dir),
                scenario_dir / "O2-rack_for_1_sku.mat", scenario_dir / "orderDuedate.xlsx"]

    def load(self, filepath: str | Path, use_cache: bool = False) -> BaseWarehouseDomain:
        parsed = self.parse_instance(filepath)
        return self.build_domain_with_layout(parsed, self.build_layout(parsed))

    def parse_instance(self, filepath: str | Path) -> MaInstance:
        folder = self._resolve(filepath)
        match = _INSTANCE_DIR.match(folder.name)
        if match is None:
            raise ValueError(f"Not an instance folder <batches>_<pickers>_optimal_solution: {folder}")
        scenario_dir = folder.parent
        mat = dict(squeeze_me=True, struct_as_record=False)
        orders = tuple(_quantities(order.sku_index, order.sku_demand) for order in
                       np.atleast_1d(loadmat(_order_file(scenario_dir), **mat)["order"]))
        stock = tuple(_quantities(shelf.sku_index, shelf.sku_inventory) for shelf in
                      np.atleast_1d(loadmat(scenario_dir / "O2-rack_for_1_sku.mat", **mat)["shelf"]))
        due_dates = tuple(float(due) for due in _sheet(scenario_dir / "orderDuedate.xlsx").flat)
        distances = _sheet(scenario_dir / "Distance.xlsx")
        instance = MaInstance(scenario_dir, int(match["batches"]), int(match["pickers"]),
                              orders, stock, due_dates, distances)
        self._validate(instance)
        return instance

    def _validate(self, instance: MaInstance) -> None:
        n_nodes = len(instance.stock) + 1
        if len(instance.due_dates) != len(instance.orders):
            raise ValueError("Every order needs exactly one due date")
        if instance.distances.shape != (n_nodes, n_nodes):
            raise ValueError("The distance matrix must cover all locations and the depot")
        if not (np.allclose(instance.distances, instance.distances.T)
                and np.allclose(np.diag(instance.distances), 0)):
            raise ValueError("The distance matrix must be symmetric with a zero diagonal")
        if instance.picker_count > len(self.picker_profiles):
            raise ValueError(f"{instance.picker_count} pickers, but only "
                             f"{len(self.picker_profiles)} picker profiles")
        if math.ceil(len(instance.orders) / instance.cart_capacity) != instance.batch_count:
            raise ValueError("No cart capacity yields the prescribed number of batches")
        demand: dict[int, int] = {}
        for order in instance.orders:
            for sku, units in order.items():
                demand[sku] = demand.get(sku, 0) + units
        supply: dict[int, int] = {}
        for shelf in instance.stock:
            for sku, units in shelf.items():
                supply[sku] = supply.get(sku, 0) + units
        short = {sku: units for sku, units in demand.items() if units > supply.get(sku, 0)}
        if short:
            raise ValueError(f"Stock cannot cover the demand of SKUs {sorted(short)}")

    def layout_signature(self, parsed: MaInstance) -> dict:
        return {"distances_sha256": hashlib.sha256(
            np.ascontiguousarray(parsed.distances).tobytes()).hexdigest(),
                "n_locations": len(parsed.stock)}

    def build_layout(self, parsed: MaInstance) -> LayoutData:
        """The aisle layout described in the module docstring.

        Raises ``ValueError`` if its shortest paths differ from the archive's
        distances. No ``LayoutParameters`` are set: the uniform aisle model
        behind them puts both faces of an aisle on one node, so it cannot
        express the 2 m between them.
        """
        n_locations = len(parsed.stock)
        if n_locations % SLOTS_PER_FACE:
            raise ValueError(f"{n_locations} locations do not fill faces of "
                             f"{SLOTS_PER_FACE} slots")
        graph = ladder_graph(parsed.n_faces)
        nodes = list(graph.nodes())
        adjacency = nx.to_scipy_sparse_array(graph, nodelist=nodes, weight="weight", dtype=float)
        shortest, predecessors = floyd_warshall(adjacency, directed=False,
                                                return_predecessors=True)
        index = {node: i for i, node in enumerate(nodes)}
        archive = [index[location_node(i, parsed.n_faces)] for i in range(1, n_locations + 1)]
        archive.append(index[DEPOT])
        if not np.allclose(shortest[np.ix_(archive, archive)], parsed.distances):
            raise ValueError("The distance matrix does not match the aisle layout")
        network = LayoutNetwork(
            graph=graph,
            distance_matrix=pd.DataFrame(shortest, index=nodes, columns=nodes),
            predecessor_matrix=predecessors,
            closest_node_to_start=(1, 0),
            min_aisle_position=0,
            max_aisle_position=SLOTS_PER_FACE + 1,
            start_node=DEPOT,
            end_node=DEPOT,
            node_list=nodes,
        )
        return LayoutData(tpe=LayoutType.CONVENTIONAL, layout_network=network)

    def build_domain_with_layout(self, parsed: MaInstance,
                                 layout: LayoutData) -> BaseWarehouseDomain:
        cart = PickCart(n_dimension=1, capacities=[parsed.cart_capacity],
                        dimensions=[DimensionType.ORDERS], n_boxes=1, box_can_mix_orders=True)
        resources = Resources(tpe=ResourceType.HUMAN, resources=[
            Resource(id=picker, speed=speed, time_per_pick=pick_time,
                     tour_setup_time=self.setup_seconds, pick_cart=cart,
                     capacity=parsed.cart_capacity)
            for picker, (speed, pick_time)
            in enumerate(self.picker_profiles[:parsed.picker_count], start=1)
        ])
        storage = StorageLocations(
            tpe=StorageType.SCATTERED,
            locations=[Location(*location_node(location, parsed.n_faces),
                                article_id=sku, amount=units)
                       for location, shelf in enumerate(parsed.stock, start=1)
                       for sku, units in shelf.items()],
            finite_stock=True,
        )
        storage.build_article_location_mapping()
        skus = sorted({sku for order in parsed.orders for sku in order}
                      | {sku for shelf in parsed.stock for sku in shelf})
        orders = OrdersDomain(
            tpe=OrderType.UNIT_DEMAND if parsed.unit_demand else OrderType.GENERAL_DEMAND,
            orders=[Order(order_id=order_id, due_date=parsed.due_dates[order_id - 1],
                          order_date=0.0,
                          order_positions=[OrderPosition(order_id, sku, units)
                                           for sku, units in order.items()])
                    for order_id, order in enumerate(parsed.orders, start=1)],
        )
        return BaseWarehouseDomain(
            problem_class="OBSRP",
            objective="comprehensive",
            layout=layout,
            articles=Articles(tpe=ArticleType.STANDARD,
                              articles=[Article(article_id=sku) for sku in skus]),
            orders=orders,
            resources=resources,
            storage=storage,
            warehouse_info=WarehouseInfo(tpe=WarehouseInfoType.OFFLINE),
        )

    def _resolve(self, path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else self.data_dir / path
