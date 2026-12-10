"""Warehouse benchmark setup and reporting around the generic pipeline runner."""

import csv
import json
import os
import time
import uuid
from pathlib import Path

from luigi.task_register import Register
from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards
from ware_ops_algos.taxonomy.taxonomy import TAXONOMY

from ware_ops_pipes.execution.evaluator import ExistingResultEvaluator, LuigiPipelineEvaluator
from ware_ops_pipes.pipelines.component_registry import build_component_registry
from ware_ops_pipes.pipelines.pipeline_params import set_pipeline_params
from ware_ops_pipes.ranking.metrics import SummaryValueReader, metric_for
from ware_ops_pipes.ranking.ranking import RankingEvaluator
from ware_ops_pipes.search import BayesianSearch, ExhaustiveSearch
from ware_ops_pipes.synthesis.pipeline_space import PipelineSpaceBuilder
from ware_ops_pipes.synthesis.runner import PipelineRunner


def text_instances(directory: Path) -> list[tuple[str, list[Path]]]:
    return [(path.stem, [path]) for path in Path(directory).glob("*.txt")
            if path.is_file()]


class WarehouseBenchmark:
    """Run one search per instance with warehouse setup and scoped reporting.

    ``strategy_factory(cards_by_name, metric, instance_name)`` supplies a
    search policy per instance; exhaustive search is used when no factory is
    provided.
    """

    def __init__(self, instance_set_name, instances, loader, project_root, data_card,
                 excluded=(), max_candidates=None, strategy_factory=None,
                 replay=False, workers=None, verbose=True,
                 time_limit_sec=None, gen_tour=False, ranker=RankingEvaluator):
        self.instance_set_name = instance_set_name
        self.instances = list(instances)
        self.loader = loader
        self.project_root = Path(project_root)
        self.data_card = data_card
        self.excluded = excluded
        self.max_candidates = max_candidates
        self.strategy_factory = strategy_factory
        self.replay = replay
        default_workers = 1 if os.name == "nt" else 2
        self.workers = (workers if workers is not None else
                        int(os.environ.get("LUIGI_WORKERS", default_workers)))
        self.verbose = verbose
        self.time_limit_sec = time_limit_sec
        self.gen_tour = gen_tour
        self.ranker = ranker
        self.pipeline_runtimes = {}
        self.algorithm_cards = load_packaged_algo_cards()
        self.component_registry = build_component_registry(self.algorithm_cards)
        self.cards_by_name = {card.algo_name: card for card in self.algorithm_cards}
        if self.verbose:
            print(f"Loaded {len(self.algorithm_cards)} model cards")

    def _select_instances(self, instances):
        """Select the fixed benchmark cohort, then its deterministic CI shard."""
        instances = sorted(instances, key=lambda item: item[0])
        instances_by_name = {name: (name, paths) for name, paths in instances}
        sample_size = int(os.environ.get(
            "BENCHMARK_SAMPLE_SIZE", os.environ.get("BENCHMARK_MAX_INSTANCES", "100")
        ))
        manifest_path = Path(os.environ.get(
            "BENCHMARK_SAMPLE_MANIFEST",
            self.project_root / "experiments" / "benchmark_samples.json",
        ))
        require_manifest = os.environ.get(
            "BENCHMARK_REQUIRE_SAMPLE_MANIFEST", "false"
        ).lower() in {"1", "true", "yes"}

        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
            selected_names = manifest.get("sets", {}).get(self.instance_set_name)
            if selected_names is None:
                if require_manifest:
                    raise KeyError(f"No sample cohort for {self.instance_set_name} in {manifest_path}")
            else:
                if sample_size > 0:
                    selected_names = selected_names[:sample_size]
                missing = [name for name in selected_names if name not in instances_by_name]
                if missing:
                    raise FileNotFoundError(
                        f"Sample manifest references {len(missing)} missing instances "
                        f"for {self.instance_set_name}: {missing[:5]}"
                    )
                instances = [instances_by_name[name] for name in selected_names]
        elif require_manifest:
            raise FileNotFoundError(f"Required sample manifest not found: {manifest_path}")
        elif sample_size > 0:
            instances = instances[:sample_size]

        shard_count = int(os.environ.get("BENCHMARK_SHARD_COUNT", "1"))
        shard_index = int(os.environ.get("BENCHMARK_SHARD_INDEX", "0"))
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError(f"Invalid benchmark shard {shard_index}/{shard_count}")
        return instances[shard_index::shard_count]

    def run_all(self):
        instances = self._select_instances(self.instances)
        print(f"\nInstance Set: {self.instance_set_name}; found {len(instances)} instances")
        failures = []
        for instance_name, paths in instances:
            try:
                self.run_instance(instance_name, paths)
            except Exception as error:
                failures.append((instance_name, error))
                print(f"ERROR: processing {instance_name}: {error}")
                if self.verbose:
                    import traceback
                    traceback.print_exc()
        self.save_runtimes()
        if failures:
            names = ", ".join(name for name, _ in failures)
            raise RuntimeError(
                f"{len(failures)}/{len(instances)} benchmark instances failed: {names}"
            ) from failures[0][1]

    def run_instance(self, instance_name, file_paths):
        os.environ["BENCHMARK_INSTANCE_TOKEN"] = uuid.uuid4().hex
        Register.clear_instance_cache()
        print(f"\nProcessing: {instance_name}")
        started = time.perf_counter()
        output_folder = (self.project_root / "experiments" / "output" /
                         self.instance_set_name / instance_name)
        output_folder.mkdir(parents=True, exist_ok=True)
        loader_kwargs = (self.loader.pipeline_loader_kwargs()
                         if hasattr(self.loader, "pipeline_loader_kwargs") else {})
        set_pipeline_params(
            output_folder=str(output_folder),
            data_cache_folder=str(self.project_root / "experiments" / "output" / "_data_cache"),
            instance_set_name=self.instance_set_name,
            instance_name=instance_name,
            instance_path=str(file_paths[0]),
            instances_dir=str(self.loader.data_dir),
            loader_cls=type(self.loader),
            loader_kwargs=loader_kwargs,
            time_limit_seconds=self.time_limit_sec,
            gen_tour=self.gen_tour,
        )
        metric = metric_for(self.data_card)
        read_value = SummaryValueReader(metric)
        evaluator = (ExistingResultEvaluator(read_value) if self.replay
                     else LuigiPipelineEvaluator(read_value, workers=self.workers))
        strategy = (self.strategy_factory(self.cards_by_name, metric, instance_name)
                    if self.strategy_factory else ExhaustiveSearch())
        space = PipelineSpaceBuilder(
            self.algorithm_cards, self.component_registry, self.data_card,
            excluded=self.excluded, max_candidates=self.max_candidates,
            verbose=self.verbose,
        )
        runner = PipelineRunner(space, strategy, evaluator)
        observations = runner.run()
        if observations:
            paths = [pipeline.output()["summary"].path for pipeline, _ in observations]
            ranking_path = None
            if isinstance(strategy, BayesianSearch):
                tag = (f"{strategy.name}_seed{strategy.seed}_initial{strategy.n_initial}"
                       f"_budget{strategy.budget}")
                ranking_path = output_folder / f"ranking_{metric.name}_{tag}.csv"
                trajectory_path = output_folder / f"search_trajectory_{tag}.csv"
                best = float("inf") if metric.direction == "min" else float("-inf")
                with trajectory_path.open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=[
                        "evaluation", "pipeline_chain_fingerprint", "value", "best_so_far",
                    ])
                    writer.writeheader()
                    for step, (pipeline, value) in enumerate(observations, start=1):
                        best = min(best, value) if metric.direction == "min" else max(best, value)
                        writer.writerow({
                            "evaluation": step,
                            "pipeline_chain_fingerprint": pipeline.chain_fingerprint(),
                            "value": value,
                            "best_so_far": best,
                        })
            ranking = self.ranker(str(output_folder), instance_name,
                                  self.data_card, TAXONOMY).evaluate(
                                      summary_paths=paths, output_path=ranking_path
                                  )
            if not ranking.empty:
                best = ranking.iloc[0]
                print(f"Best: {best['pipeline_id']} = {best['value']:.2f}")
        else:
            print("WARNING: No valid pipelines found!")
        self.pipeline_runtimes[instance_name] = {
            **runner.timings, "total": time.perf_counter() - started,
        }
        return observations

    def save_runtimes(self):
        folder = self.project_root / "experiments" / "output" / "runtimes"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / f"{self.instance_set_name}.json").open("w") as file:
            json.dump(self.pipeline_runtimes, file, indent=2)
