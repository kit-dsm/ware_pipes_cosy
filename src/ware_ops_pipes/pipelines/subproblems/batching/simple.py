"""Batchers that only need the pick cart and the articles (see ``MultiOrderBatching``)."""

from ware_ops_algos.algorithms import DueDateBatching, FifoBatching, OrderNrFifoBatching, RandomBatching

from ware_ops_pipes.pipelines.templates.cosy_template import MultiOrderBatching


class FiFo(MultiOrderBatching):
    abstract = False
    algo_cls = FifoBatching


class OrderNrFiFo(MultiOrderBatching):
    abstract = False
    algo_cls = OrderNrFifoBatching


class DueDate(MultiOrderBatching):
    abstract = False
    algo_cls = DueDateBatching


class Random(MultiOrderBatching):
    abstract = False
    algo_cls = RandomBatching
