"""A corrected loader must not leave results of the wrong one behind."""

import pytest

from ware_ops_pipes.data_loaders import HesslerIrnichLoader
from ware_ops_pipes.pipelines.templates import cosy_template
from ware_ops_pipes.pipelines.templates.cosy_template import InstanceLoader, LayoutLoader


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
