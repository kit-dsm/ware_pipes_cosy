"""A corrected loader must not leave results of the wrong one behind."""

import sys
from pathlib import Path

import pytest

from ware_ops_pipes.data_loaders import HesslerIrnichLoader
from ware_ops_pipes.pipelines.templates import cosy_template
from ware_ops_pipes.pipelines.templates.cosy_template import InstanceLoader, LayoutLoader

EVALUATION = Path(__file__).parents[1] / "experiments" / "evaluation"


class _Loader(HesslerIrnichLoader):
    def parse_instance(self, path):
        return {}

    def layout_signature(self, parsed):
        return {}


@pytest.fixture
def task(tmp_path):
    def create(cls):
        task = cls.__new__(cls)
        task.pipeline_params = cosy_template.get_pipeline_params().__class__(
            loader_cls=_Loader, instances_dir=str(tmp_path), instance_path=str(tmp_path / "a.txt"))
        return task
    return create


@pytest.mark.parametrize(("cls", "key"), [
    (LayoutLoader, "_layout_key"), (InstanceLoader, "own_fingerprint")])
def test_changed_loader_gives_new_file_names(task, monkeypatch, cls, key):
    before = getattr(task(cls), key)()
    assert getattr(task(cls), key)() == before
    monkeypatch.setattr(cosy_template, "fingerprint", lambda _: "changed")
    assert getattr(task(cls), key)() != before


def test_old_results_of_corrected_loaders_are_dropped(monkeypatch):
    pytest.importorskip("orjson")
    monkeypatch.syspath_prepend(str(EVALUATION))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    import pandas as pd
    from build_results_cache import merge_results

    def rows(sets, pipeline, **columns):
        return pd.DataFrame([{"instance_set": s, "instance_name": "a",
                              "pipeline_chain_fingerprint": pipeline, **columns} for s in sets])

    sets = ["MuterOencan", "KrisSmallDataCorrected", "SPRP"]
    history = rows(sets, "history")
    restored = rows(sets, "restored", loader_fingerprint=None)
    new = rows(sets, "new", loader_fingerprint="abc")
    merged = merge_results(history, pd.concat([restored, new]))
    kept = merged.groupby("instance_set")["pipeline_chain_fingerprint"].agg(set).to_dict()
    assert kept == {"MuterOencan": {"new"}, "KrisSmallDataCorrected": {"new"},
                    "SPRP": {"history", "restored", "new"}}
    assert set(merge_results(history, pd.DataFrame())["instance_set"]) == {"SPRP"}
