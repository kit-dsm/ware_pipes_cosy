from abc import ABC

import copy
import hashlib
import json
import os
import re
import time
from functools import cache
from os.path import join as pjoin
from pathlib import Path
from typing import Sequence, Callable

import luigi
import yaml
from cosy_luigi import CoSyLuigiTask, CoSyLuigiTaskParameter

from ware_ops_algos.algorithms.algorithm_interfaces import (
    CombinedRoutingSolution,
    RoutingSolution,
    ItemAssignmentSolution,
    BatchObject,
)
from ware_ops_algos.algorithms import (
    Batching,
    Routing,
    BatchingSolution,
    ItemAssignment,
    RoutingBatchingAssigning,
    build_jobs,
    PriorityScheduler,
)
from ware_ops_algos.domain_models import OrdersDomain
from ware_ops_algos.utils.fingerprint import fingerprint

from ware_ops_pipes.pipelines.algorithm_kwargs import layout_kwargs, node_index_kwargs
from ware_ops_pipes.pipelines.graph import walk
from ware_ops_pipes.pipelines.io_helpers import dump_pickle, load_pickle, dump_json
from ware_ops_pipes.pipelines.pipeline_params import get_pipeline_params
from ware_ops_pipes.synthesis.pipeline_provenance import collect_from_graph
from ware_ops_pipes.benchmark_results.features import instance_features, loader_timing
from ware_ops_pipes.ranking.objectives import schedule_objectives


_SAFE_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_path_part(value: str) -> str:
    value = _SAFE_CHARS.sub("_", value)
    return value.strip("._-") or "x"

def _hash_json(payload: dict, n: int = 12) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:n]


@cache
def _algorithm_class_fingerprint(cls: type) -> str:
    # A loaded class has stable source throughout a benchmark process. Avoid
    # reparsing and unparsing its AST for every candidate Luigi task.
    return fingerprint(cls)


def class_fingerprint_payload(cls) -> dict:
    return {
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "fingerprint": _algorithm_class_fingerprint(cls),
    }


class PipelineTask(CoSyLuigiTask):
    """A task that reads the run settings (instance, folders, loader, limits).

    The settings are copied when the task is created, so tasks built for one
    instance keep their values after ``set_pipeline_params`` moves on.
    """

    def __init__(self, *args, **kwargs):
        self.pipeline_params = copy.copy(get_pipeline_params())
        super().__init__(*args, **kwargs)

    def _loader(self):
        return self.pipeline_params.loader_cls(
            instances_dir=Path(self.pipeline_params.instances_dir),
            **(self.pipeline_params.loader_kwargs or {}),
        )


def _write_timing(path: str, started: float, parsed_at: float, built_at: float) -> None:
    dump_json(path, {
        "instance_token": os.environ.get("BENCHMARK_INSTANCE_TOKEN"),
        "parse_time": parsed_at - started,
        "build_time": built_at - parsed_at,
        "total_time": time.perf_counter() - started,
    })


class BaseComponent(PipelineTask):
    """
    Base task for CoSy-Luigi benchmark pipelines.

    Important:
    Do not use self.task_id in output paths. With CoSy-Luigi, task_id may include
    generated target information, which can recursively inject absolute paths into
    filenames, especially on Windows.
    """

    algo_cls = None

    def load(self, requirement: str, output_key: str):
        """Unpickle one output of a required task, e.g. ``self.load("instance", "layout")``."""
        return load_pickle(self.input()[requirement][output_key].path)

    def config_fingerprint_payload(self) -> dict:
        """
        Semantic configuration of this component.

        Override this only for configured components, for example:
        LocalSearchBatching with a specific seed heuristic, routing evaluator,
        neighborhood, random seed, or iteration limit.

        Do not include upstream inputs here. Upstream dependencies are handled
        by chain_fingerprint().
        """
        return {}

    def algo_fingerprint(self) -> str:
        """
        Fingerprint of the base algorithm implementation.

        This answers: did the implementation class itself change?
        """
        if self.algo_cls is None:
            return ""

        return _algorithm_class_fingerprint(self.algo_cls)

    def own_fingerprint(self) -> str:
        """
        Fingerprint of this configured component.

        For a plain algorithm task:
            own_fingerprint == fingerprint(algo_cls)

        For a configured algorithm task:
            own_fingerprint == hash(fingerprint(algo_cls), config)

        For non-algorithm tasks:
            own_fingerprint == hash(task class, config)
        """
        config = self.config_fingerprint_payload()
        algo_fp = self.algo_fingerprint()

        if self.algo_cls is not None and not config:
            return algo_fp

        if self.algo_cls is not None:
            payload = {
                "algo": class_fingerprint_payload(self.algo_cls),
                "config": config,
            }
            return _hash_json(payload)

        payload = {
            "task_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "config": config,
        }
        return _hash_json(payload)

    def chain_fingerprint(self) -> str:
        """
        Fingerprint of this stage plus all upstream stages.

        If an upstream algorithm changes, all downstream output paths change too.
        """
        req = self.requires()
        deps = req.values() if isinstance(req, dict) else req

        upstream = sorted(
            dep.chain_fingerprint()
            for dep in deps
            if isinstance(dep, BaseComponent)
        )

        payload = "\x00".join([*upstream, self.own_fingerprint()])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def task_path_key(self) -> str:
        """
        Human-readable configured component key.

        Use the concrete task class name rather than algo_cls.__name__ because
        different configured variants may wrap the same base algorithm class.
        """
        name = type(self).__name__
        own_fp = self.own_fingerprint()

        if own_fp:
            return f"{_safe_path_part(name)}@{own_fp[:8]}"

        return _safe_path_part(name)

    def get_luigi_local_target_with_task_id(self, out_name: str) -> luigi.LocalTarget:
        chain_fp = self.chain_fingerprint()
        task_key = self.task_path_key()

        out_path = Path(out_name)
        stem = _safe_path_part(out_path.stem)
        suffix = out_path.suffix

        filename = f"{task_key}__{chain_fp}__{stem}{suffix}"

        return luigi.LocalTarget(
            pjoin(
                self.pipeline_params.output_folder,
                filename,
            )
        )

    def _output_path(self, output_key: str) -> str:
        path = self.output()[output_key].path
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        return path

    def dump_output_pickle(self, output_key: str, obj) -> None:
        dump_pickle(self._output_path(output_key), obj)

    def dump_output_json(self, output_key: str, obj) -> None:
        dump_json(self._output_path(output_key), obj)


class AlgorithmRunConfig(PipelineTask):
    def load_config(self) -> dict:
        path = self.pipeline_params.algorithm_config_path

        if not path:
            return {}

        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def output(self):
        return {
            "config": luigi.LocalTarget(
                pjoin(
                    self.pipeline_params.output_folder,
                    "algorithm_run_config.json",
                )
            )
        }

    def run(self):
        os.makedirs(os.path.dirname(self.output()["config"].path), exist_ok=True)
        dump_json(self.output()["config"].path, self.load_config())


# ─────────────────────────── Loading ────────────────────────────────────────
def _loader_version(loader_cls) -> dict:
    """The loader's ``cache_version`` as a cache-key entry; empty when unset,
    so loaders without one keep their keys."""
    version = getattr(loader_cls, "cache_version", None)
    return {} if version is None else {"loader_version": version}


class LayoutLoader(PipelineTask):
    def _layout_key(self) -> str:
        loader = self._loader()
        parsed = loader.parse_instance(Path(self.pipeline_params.instance_path))

        payload = {
            "loader": (
                f"{self.pipeline_params.loader_cls.__module__}."
                f"{self.pipeline_params.loader_cls.__qualname__}"
            ),
            "loader_kwargs": self.pipeline_params.loader_kwargs or {},
            "layout_signature": loader.layout_signature(parsed),
            **_loader_version(self.pipeline_params.loader_cls),
        }

        return _hash_json(payload, n=16)

    def output(self):
        return {
            "layout": luigi.LocalTarget(
                pjoin(
                    self.pipeline_params.data_cache_folder,
                    f"layout__{self._layout_key()}.pkl",
                )
            )
        }

    def run(self):
        loader = self._loader()
        started = time.perf_counter()
        parsed = loader.parse_instance(Path(self.pipeline_params.instance_path))
        parsed_at = time.perf_counter()
        layout = loader.build_layout(parsed)
        built_at = time.perf_counter()

        target = self.output()["layout"]
        os.makedirs(os.path.dirname(target.path), exist_ok=True)

        # Layouts are shared between instances; write atomically so parallel
        # workers never read a half-written file.
        tmp_path = f"{target.path}.tmp.{os.getpid()}"
        dump_pickle(tmp_path, layout)
        os.replace(tmp_path, target.path)
        _write_timing(f"{target.path}.timing.json", started, parsed_at, built_at)


def file_sha256(param: Path) -> str:
    digest = hashlib.sha256()
    with param.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def instance_hash(params) -> str:
    """Hash of the files an instance is read from.

    A loader whose instance spans several files lists them in
    ``source_files``; a single file hashes as that file alone, as before.
    """
    path = Path(params.instance_path)
    files = [path]
    if hasattr(params.loader_cls, "source_files"):
        loader = params.loader_cls(instances_dir=Path(params.instances_dir),
                                   **(params.loader_kwargs or {}))
        files = loader.source_files(path)
    if len(files) == 1:
        return file_sha256(Path(files[0]))
    return hashlib.sha256("".join(file_sha256(Path(f)) for f in files).encode()).hexdigest()


class InstanceLoader(BaseComponent):
    layout_loader = CoSyLuigiTaskParameter(LayoutLoader)

    def config_fingerprint_payload(self) -> dict:
        return {
            "instance_set_name": self.pipeline_params.instance_set_name,
            "instance_name": self.pipeline_params.instance_name,
            "instance_path": self.pipeline_params.instance_path,
            "instance_file_hash": instance_hash(self.pipeline_params),
            "loader": (
                f"{self.pipeline_params.loader_cls.__module__}."
                f"{self.pipeline_params.loader_cls.__qualname__}"
            ),
            "loader_kwargs": self.pipeline_params.loader_kwargs or {},
            **_loader_version(self.pipeline_params.loader_cls),
        }

    def output(self):
        return {
            "orders": self.get_luigi_local_target_with_task_id("orders.pkl"),
            "resources": self.get_luigi_local_target_with_task_id("resources.pkl"),
            "layout": self.layout_loader.output()["layout"],
            "articles": self.get_luigi_local_target_with_task_id("articles.pkl"),
            "storage": self.get_luigi_local_target_with_task_id("storage.pkl"),
            "warehouse_info": self.get_luigi_local_target_with_task_id("warehouse_info.pkl"),
        }

    def run(self):
        loader = self._loader()
        started = time.perf_counter()
        parsed = loader.parse_instance(Path(self.pipeline_params.instance_path))
        parsed_at = time.perf_counter()

        layout = load_pickle(self.input()["layout_loader"]["layout"].path)
        domain = loader.build_domain_with_layout(parsed, layout)
        built_at = time.perf_counter()

        self.dump_output_pickle("orders", domain.orders)
        self.dump_output_pickle("resources", domain.resources)
        self.dump_output_pickle("articles", domain.articles)
        self.dump_output_pickle("storage", domain.storage)
        self.dump_output_pickle("warehouse_info", domain.warehouse_info)
        _write_timing(f"{self.output()['orders'].path}.timing.json",
                      started, parsed_at, built_at)


# ─────────────────────────── Item Assignment ────────────────────────────────

class AbstractItemAssignment(BaseComponent, ABC):
    instance = CoSyLuigiTaskParameter(InstanceLoader)

    def get_inited_item_assigner(self) -> ItemAssignment:
        ...

    def output(self):
        return {
            "item_assignment_sol": self.get_luigi_local_target_with_task_id("item_assignment_sol.pkl")
        }

    def run(self):
        orders_domain = load_pickle(self.input()["instance"]["orders"].path)
        selector = self.get_inited_item_assigner()
        ia_sol = selector.solve(orders_domain.orders)
        orders_domain.orders = ia_sol.resolved_orders
        self.dump_output_pickle("item_assignment_sol", ia_sol)


# ─────────────────────────── Batching ───────────────────────────────────────

class AbstractBatching(BaseComponent, ABC):
    instance = CoSyLuigiTaskParameter(InstanceLoader)
    item_assignment_sol = CoSyLuigiTaskParameter(AbstractItemAssignment)
    run_config = CoSyLuigiTaskParameter(AlgorithmRunConfig)

    def output(self):
        return {
            "batching_sol": self.get_luigi_local_target_with_task_id("batching_sol.pkl")
        }


class SingleOrderBatching(AbstractBatching):
    # raw input, no algorithm -> no algo_cls
    def run(self):
        ia_sol: ItemAssignmentSolution = load_pickle(
            self.input()["item_assignment_sol"]["item_assignment_sol"].path
        )
        resolved_orders = ia_sol.resolved_orders

        batches = [BatchObject(batch_id=0, orders=[order]) for order in resolved_orders]

        batching_solution = BatchingSolution(batches=batches)
        batching_solution.execution_time = 0
        batching_solution.algo_name = "RawInput"
        self.dump_output_pickle("batching_sol", batching_solution)


class MultiOrderBatching(AbstractBatching, ABC):
    def get_inited_batcher(self) -> Batching:
        """Default for batchers that only need the pick cart and the articles."""
        return self.algo_cls(
            pick_cart=self.load("instance", "resources").resources[0].pick_cart,
            articles=self.load("instance", "articles"),
        )

    def run(self):
        batcher: Batching = self.get_inited_batcher()
        ia_sol: ItemAssignmentSolution = load_pickle(
            self.input()["item_assignment_sol"]["item_assignment_sol"].path
        )
        resolved_orders = ia_sol.resolved_orders
        batching_sol: BatchingSolution = batcher.solve(resolved_orders)

        if batcher.__class__.__name__ in ["SeedBatching", "ClarkAndWrightBatching", "LocalSearchBatching"]:
            batching_sol.algo_name = batcher.algo_name
        else:
            batching_sol.algo_name = batcher.__class__.__name__

        self.dump_output_pickle("batching_sol", batching_sol)


# ─────────────────────────── Routing ────────────────────────────────────────

class AbstractPickerRouting(BaseComponent, ABC):
    instance = CoSyLuigiTaskParameter(InstanceLoader)
    run_config = CoSyLuigiTaskParameter(AlgorithmRunConfig)

    def _get_inited_router(self, start_node: tuple[float, float] | None = None) -> Routing:
        ...

    def output(self):
        return {
            "routing_sol": self.get_luigi_local_target_with_task_id("routing_sol.pkl")
        }


class PickerRouting(AbstractPickerRouting, ABC):
    batching_sol = CoSyLuigiTaskParameter(AbstractBatching)

    def _get_inited_router(self) -> Routing:
        """Default for graph-based routing heuristics: layout plus node index."""
        layout = self.load("instance", "layout")
        return self.algo_cls(
            **layout_kwargs(layout, self.load("instance", "resources")),
            **node_index_kwargs(layout),
            gen_tour=False,
            gen_item_sequence=True,
        )

    def run(self):
        router: Routing = self._get_inited_router()
        batching_sol: BatchingSolution = load_pickle(
            self.input()["batching_sol"]["batching_sol"].path
        )
        routing_sols = []
        for batch in batching_sol.batches:
            routing_solution = router.solve(batch.pick_positions)
            routing_solution.route.batch = batch
            routing_sols.append(routing_solution)
            router.reset_parameters()
        self.dump_output_pickle("routing_sol", routing_sols)


class CombinedIAR(AbstractPickerRouting, ABC):
    # instance only (inherited); no batching upstream
    def run(self):
        orders_domain: OrdersDomain = load_pickle(self.input()["instance"]["orders"].path)
        orders = orders_domain.orders
        router: Routing = self._get_inited_router()
        routing_sols = []
        for order in orders:
            pick_list = [pp for pp in order.order_positions]
            routing_solution = router.solve(pick_list)
            routing_sols.append(routing_solution)
            router.reset_parameters()
        self.dump_output_pickle("routing_sol", routing_sols)


class CombinedBR(AbstractPickerRouting, ABC):
    item_assignment_sol = CoSyLuigiTaskParameter(AbstractItemAssignment)

    def _get_inited_router(self, start_node: tuple[float, float] | None = None) -> RoutingBatchingAssigning:
        ...

    def run(self):
        ia_sol: ItemAssignmentSolution = load_pickle(
            self.input()["item_assignment_sol"]["item_assignment_sol"].path
        )
        resolved_orders = ia_sol.resolved_orders
        router = self._get_inited_router()
        combined_solution: CombinedRoutingSolution = router.solve(resolved_orders)
        self.dump_output_pickle("routing_sol", combined_solution)


# ─────────────────────────── Scheduling ─────────────────────────────────────

class AbstractScheduling(BaseComponent, ABC):
    instance = CoSyLuigiTaskParameter(InstanceLoader)
    routing_sol = CoSyLuigiTaskParameter(AbstractPickerRouting)
    run_config = CoSyLuigiTaskParameter(AlgorithmRunConfig)

    def output(self):
        return {
            "scheduling_sol": self.get_luigi_local_target_with_task_id("scheduling_sol.pkl")
        }

    def _get_inited_scheduler(self) -> PriorityScheduler:
        """Default for priority-rule schedulers, which only need the pickers."""
        return self.algo_cls(self.load("instance", "resources"))

    def run(self):
        routing_solutions = self.load("routing_sol", "routing_sol")
        resources = self.load("instance", "resources")

        if isinstance(routing_solutions, CombinedRoutingSolution):
            routes = routing_solutions.routes
        else:
            routes = [routing_solution.route for routing_solution in routing_solutions]

        jobs = build_jobs(routes, resources)
        scheduler = self._get_inited_scheduler()
        scheduling_solution = scheduler.solve(jobs)
        scheduling_solution.algo_name = scheduler.__class__.__name__
        self.dump_output_pickle("scheduling_sol", scheduling_solution)


# ─────────────────────────── Result Aggregation ──────────────────────────────

class AbstractResultAggregation(BaseComponent):

    def output(self):
        return {
            "summary": self.get_luigi_local_target_with_task_id("summary.json")
        }

    @classmethod
    def constraints(cls) -> Sequence[Callable[..., bool]]:
        return [configured_routing_constraint]

    def _collect(self) -> dict[str, dict]:
        return collect_from_graph(self)

    def _build_provenance_summary(self, summary: dict) -> dict[str, dict]:
        collected = self._collect()

        summary["instance_name"] = self.pipeline_params.instance_name
        summary["instance_set"] = self.pipeline_params.instance_set_name
        summary["pipeline_chain_fingerprint"] = self.chain_fingerprint()

        instance_task = next((task for task in walk(self) if isinstance(task, InstanceLoader)), None)
        if instance_task is None:
            raise RuntimeError("Result aggregation could not find its InstanceLoader")
        outputs = instance_task.output()
        summary["instance_features"] = instance_features(
            load_pickle(outputs["orders"].path),
            load_pickle(outputs["resources"].path),
            load_pickle(outputs["storage"].path),
            load_pickle(outputs["layout"].path),
        )
        summary["loader_timing"] = loader_timing(
            outputs["layout"].path,
            outputs["orders"].path,
            os.environ.get("BENCHMARK_INSTANCE_TOKEN"),
        )

        provenance_list = []

        for stage_name in ["item_assignment", "batching", "routing", "scheduling"]:
            if stage_name in collected:
                entry = collected[stage_name]

                provenance_list.append({
                    "stage": stage_name,
                    "algo": entry["algo"],
                    "time": entry["time"],
                    "task_class": entry["task_class"],
                    "algo_fingerprint": entry.get("algo_fingerprint"),
                    "own_fingerprint": entry.get("own_fingerprint"),
                    "chain_fingerprint": entry.get("chain_fingerprint"),
                    "config": entry.get("config"),
                    "target_path": entry.get("target_path"),
                })

                summary[f"{stage_name}_algo"] = entry["algo"]
                summary[f"{stage_name}_time"] = entry["time"]
                summary[f"{stage_name}_algo_fingerprint"] = entry.get("algo_fingerprint")
                summary[f"{stage_name}_own_fingerprint"] = entry.get("own_fingerprint")
                summary[f"{stage_name}_chain_fingerprint"] = entry.get("chain_fingerprint")
                summary[f"{stage_name}_config"] = entry.get("config")

        summary["provenance"] = provenance_list
        return collected

    @staticmethod
    def _compute_tour_summary_from_list(routing_sols: list[RoutingSolution]) -> dict:
        tour_distances = {}
        routing_times = {}
        total_distance = 0
        for tour_id, sol in enumerate(routing_sols):
            routing_times[f"tour_{tour_id}_time"] = sol.execution_time
            distance = sol.route.distance
            tour_distances[f"tour_{tour_id}_distance"] = distance
            total_distance += distance
        return {"tour_distances": tour_distances, "total_distance": total_distance, "time_per_tour": routing_times}

    @staticmethod
    def _compute_tour_summary_from_combined(combined_sol: CombinedRoutingSolution) -> dict:
        tour_distances = {}
        total_distance = 0
        for tour_id, sol in enumerate(combined_sol.routes):
            distance = sol.distance
            tour_distances[f"tour_{tour_id}_distance"] = distance
            total_distance += distance
        return {"tour_distances": tour_distances, "total_distance": total_distance, "execution_time": combined_sol.execution_time}


class ResultAggregationDistance(AbstractResultAggregation):
    routing_sol = CoSyLuigiTaskParameter(AbstractPickerRouting)

    def run(self):
        summary: dict = {}
        collected = self._build_provenance_summary(summary)
        routing_entry = collected.get("routing")
        if routing_entry is None:
            raise ValueError("No routing solution found in the task graph.")
        sol = routing_entry["solution"]
        if isinstance(sol, list):
            summary["tours_summary"] = self._compute_tour_summary_from_list(sol)
        elif isinstance(sol, CombinedRoutingSolution):
            summary["tours_summary"] = self._compute_tour_summary_from_combined(sol)
        self.dump_output_json("summary", summary)


class ResultAggregationDueDate(AbstractResultAggregation):
    instance = CoSyLuigiTaskParameter(InstanceLoader)
    scheduling_sol = CoSyLuigiTaskParameter(AbstractScheduling)

    def _evaluate_due_dates(self, scheduled_jobs, orders: OrdersDomain):
        import pandas as pd
        order_by_id = {o.order_id: o for o in orders.orders}
        records = []
        for sj in scheduled_jobs:
            job = sj.job
            for order_number in job.order_numbers:
                order = order_by_id.get(order_number)
                if order is None or order.due_date is None:
                    continue
                lateness = sj.end_time - order.due_date
                records.append({
                    "order_number": order_number,
                    "job_id": job.job_id,
                    "picker_id": sj.picker_id,
                    "arrival_time": order.order_date,
                    "release_time": job.release_time,
                    "start_time": sj.start_time,
                    "completion_time": sj.end_time,
                    "due_date": order.due_date,
                    "lateness": lateness,
                    "tardiness": max(0.0, lateness),
                    "on_time": sj.end_time <= order.due_date,
                })
        return pd.DataFrame(records)

    @staticmethod
    def _scheduled_jobs_to_frame(scheduled_jobs):
        import pandas as pd
        records = []
        for sj in scheduled_jobs:
            job = sj.job
            records.append({
                "job_id": job.job_id,
                "picker_id": sj.picker_id,
                "release_time": job.release_time,
                "start_time": sj.start_time,
                "end_time": sj.end_time,
                "processing_time": job.processing_time,
            })
        return pd.DataFrame(records)

    def run(self):
        summary: dict = {}
        collected = self._build_provenance_summary(summary)

        routing_entry = collected.get("routing")
        if routing_entry is not None:
            sol = routing_entry["solution"]
            if isinstance(sol, list):
                summary["tours_summary"] = self._compute_tour_summary_from_list(sol)
            elif isinstance(sol, CombinedRoutingSolution):
                summary["tours_summary"] = self._compute_tour_summary_from_combined(sol)

        scheduling_entry = collected.get("scheduling")
        if scheduling_entry is None:
            raise ValueError("No scheduling solution found in the task graph.")

        scheduled_jobs = scheduling_entry["solution"].jobs
        orders: OrdersDomain = load_pickle(self.input()["instance"]["orders"].path)
        due_eval = self._evaluate_due_dates(scheduled_jobs, orders)

        if due_eval.empty:
            for k in ["makespan", "on_time_rate", "avg_lateness", "avg_tardiness", "max_lateness", "max_tardiness"]:
                summary[k] = 0.0
            dump_json(self.output()["summary"].path, summary)
            return

        summary.update(schedule_objectives(scheduled_jobs, orders))
        summary["on_time_rate"] = float(due_eval["on_time"].mean() * 100.0)
        summary["avg_lateness"] = float(due_eval["lateness"].mean())
        summary["avg_tardiness"] = float(due_eval["tardiness"].mean())
        summary["max_lateness"] = float(due_eval["lateness"].max())
        summary["max_tardiness"] = float(due_eval["tardiness"].max())

        df_jobs = self._scheduled_jobs_to_frame(scheduled_jobs)
        summary["makespan"] = float(df_jobs["end_time"].max())
        summary["picker_processing_time"] = {
            str(k): float(v) for k, v in df_jobs.groupby("picker_id")["processing_time"].sum().to_dict().items()
        }
        dump_json(self.output()["summary"].path, summary)


def configured_routing_constraint(vs) -> bool:
    """A batcher that routes internally (savings, local search) must be followed
    by the same router, otherwise it optimised batches for a different router."""
    classes = [type(task) for task in walk(*vs.values())]
    internal_routers = {getattr(c, "routing_class", None) for c in classes
                        if issubclass(c, AbstractBatching)} - {None}
    if not internal_routers:
        return True
    routers = {c.algo_cls for c in classes
               if issubclass(c, AbstractPickerRouting) and c is not AbstractPickerRouting}
    return all(routers <= {internal} for internal in internal_routers)
