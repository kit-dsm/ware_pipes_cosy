"""A pipeline that fails does not stop the others, and its result says "failed" and never 0."""

import json
import shutil
import sys
from pathlib import Path

import pytest
from ware_ops_algos.domain_models import load_and_flatten_data_card

from ware_ops_pipes.data_loaders import HesslerIrnichLoader
from ware_ops_pipes.pipelines.subproblems.routing.s_shape import SShape
from ware_ops_pipes.synthesis.runner import PipelineRunner

ROOT = Path(__file__).parents[1]
INSTANCE = "unit_F1_m5_C30_a3_0"
EVALUATION = ROOT / "experiments" / "evaluation"


class _Runner(PipelineRunner):
    def discover_instances(self):
        return [(path.stem, [path]) for path in self.instances_dir.glob("*.txt")]

    def load_domain(self, instance_name, file_paths):
        raise NotImplementedError


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("LUIGI_WORKERS", "1")
    instances = tmp_path / "instances"
    instances.mkdir()

    def start():
        runner = _Runner("SPRP", instances, tmp_path / "cache", tmp_path, verbose=False,
                         data_card=load_and_flatten_data_card(ROOT / "data" / "data_cards" / "sprp.yaml"),
                         excluded=["ExactSolving", "CombinedBatchingRoutingAssigning"])
        runner.loader = HesslerIrnichLoader(str(instances), str(tmp_path / "cache"))
        runner.run_all()
        output = tmp_path / "experiments" / "output" / "SPRP"
        return {path.parent.name: json.loads(path.read_text(encoding="utf-8"))
                for path in output.glob("*/pipelines.json")}
    return instances, start


def test_the_other_pipelines_go_on(run, monkeypatch):
    instances, start = run
    shutil.copy(ROOT / "data" / "instances" / "SPRP" / f"{INSTANCE}.txt", instances)

    def broken(self):
        raise ValueError("no router today")
    monkeypatch.setattr(SShape, "_get_inited_router", broken)

    results = start()[INSTANCE]
    failed = [result for result in results if result["error"]]
    assert [(result["routing"], result["error"], result["summary"]) for result in failed] == [
        ("SShape", "ValueError: no router today", None)]
    assert len(results) > 1 and all(result["summary"] for result in results if result not in failed)

    # A later run without the error does not keep it.
    monkeypatch.undo()
    monkeypatch.setenv("LUIGI_WORKERS", "1")
    assert not any(result["error"] for result in start()[INSTANCE])


def test_the_other_instances_go_on(run):
    instances, start = run
    shutil.copy(ROOT / "data" / "instances" / "SPRP" / f"{INSTANCE}.txt", instances)
    (instances / "broken.txt").write_text("not an instance", encoding="utf-8")

    results = start()
    assert "broken.txt is incomplete" in results["broken"]["error"]
    assert not any(result["error"] for result in results[INSTANCE])


@pytest.fixture
def evaluation(monkeypatch):
    pytest.importorskip("orjson")
    pytest.importorskip("pyarrow")
    monkeypatch.syspath_prepend(str(EVALUATION))
    monkeypatch.syspath_prepend(str(EVALUATION / "website"))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)


def _pipeline(routing, summary=None, error=None):
    return {"item_assignment": "GreedyIA", "batching": "SingleOrderBatching", "routing": routing,
            "scheduling": None, "summary": summary, "error": error}


def test_results_of_a_run(evaluation, tmp_path):
    from build_results import load_pipelines, load_results
    from build_site_data import instance_set_data

    def save(instance, pipelines, **distances):
        folder = tmp_path / "SPRP" / instance
        folder.mkdir(parents=True)
        for name, distance in distances.items():
            summary = {"tours_summary": {"total_distance": distance}}
            (folder / f"{name}__1__summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (folder / "pipelines.json").write_text(json.dumps(pipelines), encoding="utf-8")

    # "old" is in the folder, but not in the list: it comes from the cache of another version.
    save("a", [_pipeline("SShape", "x__1__summary.json"), _pipeline("Return", "y__1__summary.json")], x=10, y=0, old=1)
    save("b", [_pipeline("SShape", error="ValueError: in /home/runner/work/x.pkl"),
               _pipeline("Return", "z__1__summary.json")], z=7)
    save("c", {"error": "ValueError: c.txt is incomplete"})

    df = load_results(load_pipelines(tmp_path, {"SPRP": ["a", "b", "c"]}), tmp_path)
    data = instance_set_data(df, ["a", "b", "c"])
    assert data["pipelines"] == [("GIA", "RawInput", "RET", ""), ("GIA", "RawInput", "SShape", "")]
    assert data["metrics"]["total_distance"] == [[None, 7, None], [10, None, None]]
    assert {(row, column): error for row, column, error in data["errors"]} == {
        (0, 0): "No usable solution, the distance is 0.0",
        (0, 2): "ValueError: c.txt is incomplete",
        (1, 1): "ValueError: in x.pkl",
        (1, 2): "ValueError: c.txt is incomplete",
    }
