"""Priority-rule schedulers; ``AbstractScheduling`` constructs them from the pickers."""

from ware_ops_algos.algorithms import EDDScheduling, LPTScheduling, SPTScheduling

from ware_ops_pipes.pipelines.templates.cosy_template import AbstractScheduling


class EDDScheduler(AbstractScheduling):
    abstract = False
    algo_cls = EDDScheduling


class LPTScheduler(AbstractScheduling):
    abstract = False
    algo_cls = LPTScheduling


class SPTScheduler(AbstractScheduling):
    abstract = False
    algo_cls = SPTScheduling
