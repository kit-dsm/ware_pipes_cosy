"""Read the released Ma instances into the ordinary warehouse domain."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.io import loadmat
from scipy.sparse.csgraph import floyd_warshall

from ware_ops_algos.domain_models import (
    Article, ArticleType, Articles, BaseWarehouseDomain, DimensionType,
    LayoutData, LayoutNetwork, LayoutType, Location, Order, OrderPosition,
    OrderType, OrdersDomain, PickCart, Resource, Resources, ResourceType,
    StorageLocations, StorageType, WarehouseInfo, WarehouseInfoType,
)
from ware_ops_pipes.data_loaders.base_data_loader import DataLoader


@dataclass(frozen=True)
class MaCase:
    orders: tuple[dict[int, int], ...]
    stock: tuple[dict[int, int], ...]
    due_dates: tuple[float, ...]
    distances: np.ndarray


def _values(path: Path) -> np.ndarray:
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return np.asarray(list(book.active.values), dtype=float)
    finally:
        book.close()


def _quantities(ids, amounts) -> dict[int, int]:
    result: dict[int, int] = {}
    for sku, amount in zip(np.asarray(ids).reshape(-1),
                           np.asarray(amounts).reshape(-1), strict=True):
        key = int(sku)
        result[key] = result.get(key, 0) + int(amount)
    return result


class MaLoader(DataLoader):
    """The archive supplies distances and stock, but no picker profiles."""

    def __init__(self, instances_dir: str | Path, batch_count: int,
                 picker_profiles: list[dict], setup_seconds: float,
                 cart_capacity: int):
        super().__init__(instances_dir)
        if batch_count < 1 or cart_capacity < 1 or setup_seconds < 0:
            raise ValueError("batch count, cart capacity, and setup must be valid")
        if not picker_profiles or any(p["travel_speed"] <= 0 or
                                      p["seconds_per_unit"] < 0
                                      for p in picker_profiles):
            raise ValueError("explicit positive picker profiles are required")
        self.batch_count = batch_count
        self.cart_capacity = cart_capacity
        self.profiles = picker_profiles
        self.setup_seconds = setup_seconds

    def pipeline_loader_kwargs(self) -> dict:
        return dict(batch_count=self.batch_count, picker_profiles=self.profiles,
                    setup_seconds=self.setup_seconds,
                    cart_capacity=self.cart_capacity)

    def parse_instance(self, filepath: str | Path) -> MaCase:
        path = Path(filepath)
        folder = path if path.is_dir() else path.parent
        order_files = list(folder.glob("O1-order_1_sku-Convert*.mat"))
        if len(order_files) != 1:
            raise ValueError(f"expected one Ma order file in {folder}")
        orders_raw = loadmat(order_files[0], squeeze_me=True,
                             struct_as_record=False)["order"]
        stock_raw = loadmat(folder / "O2-rack_for_1_sku.mat", squeeze_me=True,
                            struct_as_record=False)["shelf"]
        orders = tuple(_quantities(x.sku_index, x.sku_demand)
                       for x in np.atleast_1d(orders_raw))
        stock = tuple(_quantities(x.sku_index, x.sku_inventory)
                      for x in np.atleast_1d(stock_raw))
        due_dates = tuple(float(x) for x in _values(folder / "orderDuedate.xlsx").flat)
        distances = _values(folder / "Distance.xlsx")
        if len(orders) != len(due_dates) or distances.shape != (len(stock) + 1,) * 2:
            raise ValueError("inconsistent Ma instance dimensions")
        if not np.allclose(distances, distances.T) or not np.allclose(np.diag(distances), 0):
            raise ValueError("Ma distance matrix must be symmetric with zero diagonal")
        if self.batch_count * self.cart_capacity < len(orders):
            raise ValueError("prescribed batches cannot hold all orders")
        return MaCase(orders, stock, due_dates, distances)

    def layout_signature(self, parsed: MaCase) -> dict:
        return {"distances": parsed.distances.tolist()}

    def build_layout(self, parsed: MaCase) -> LayoutData:
        # A complete distance graph represents the supplied matrix; no aisle
        # geometry is inferred from it.
        nodes = [(i, 0) for i in range(1, len(parsed.stock) + 2)]
        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        for i, source in enumerate(nodes):
            for j in range(i + 1, len(nodes)):
                graph.add_edge(source, nodes[j], weight=float(parsed.distances[i, j]))
        _, predecessors = floyd_warshall(parsed.distances, directed=False,
                                          return_predecessors=True)
        network = LayoutNetwork(
            graph=graph,
            distance_matrix=pd.DataFrame(parsed.distances, index=nodes, columns=nodes),
            predecessor_matrix=predecessors,
            closest_node_to_start=nodes[-1], min_aisle_position=0,
            max_aisle_position=0, start_node=nodes[-1],
            end_node=nodes[-1], node_list=nodes,
        )
        return LayoutData(tpe=LayoutType.UNCONVENTIONAL, layout_network=network)

    def build_domain_with_layout(self, parsed: MaCase, layout: LayoutData) -> BaseWarehouseDomain:
        cart = PickCart(n_dimension=1, capacities=[self.cart_capacity],
                        dimensions=[DimensionType.ORDERS], n_boxes=1,
                        box_can_mix_orders=True)
        resources = Resources(tpe=ResourceType.HUMAN, resources=[
            Resource(id=i, speed=p["travel_speed"],
                     time_per_pick=p["seconds_per_unit"],
                     tour_setup_time=self.setup_seconds, pick_cart=cart)
            for i, p in enumerate(self.profiles, start=1)
        ])
        storage = StorageLocations(tpe=StorageType.SCATTERED, locations=[
            Location(x=i, y=0, article_id=sku, amount=qty)
            for i, contents in enumerate(parsed.stock, start=1)
            for sku, qty in contents.items()
        ])
        storage.build_article_location_mapping()
        skus = sorted({sku for order in parsed.orders for sku in order})
        return BaseWarehouseDomain(
            problem_class="OBSRP", objective="picking_time", layout=layout,
            articles=Articles(tpe=ArticleType.STANDARD,
                              articles=[Article(article_id=sku) for sku in skus]),
            orders=OrdersDomain(tpe=OrderType.STANDARD, orders=[
                Order(order_id=i, due_date=parsed.due_dates[i - 1], order_date=0.0,
                      order_positions=[OrderPosition(i, sku, qty)
                                       for sku, qty in contents.items()])
                for i, contents in enumerate(parsed.orders, start=1)
            ]),
            resources=resources, storage=storage,
            warehouse_info=WarehouseInfo(tpe=WarehouseInfoType.OFFLINE),
        )

    def load(self, filepath: str | Path, use_cache: bool = False) -> BaseWarehouseDomain:
        parsed = self.parse_instance(filepath)
        return self.build_domain_with_layout(parsed, self.build_layout(parsed))
