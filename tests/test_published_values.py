"""The website compares with published values. They belong to the instances and the metric of the benchmark."""

import json
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

from experiments.evaluation.website.build_site_data import PUBLISHED_VALUES, published_data

SAMPLES = Path(__file__).parents[1] / "experiments" / "benchmark_samples.json"


@pytest.fixture
def published():
    return pd.read_csv(PUBLISHED_VALUES, encoding="utf-8")


def test_every_value_belongs_to_an_instance_of_the_benchmark(published):
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))["sets"]
    assert not published.duplicated(["instance_set", "instance_name"]).any()
    assert (published["value"] > 0).all()
    for instance_set, rows in published.groupby("instance_set"):
        assert set(rows["instance_name"]) <= set(samples[instance_set])


def test_instances_without_a_published_value_have_none(published):
    known = published[published["instance_set"] == "FoodmartData"].iloc[0]
    data = published_data(published, "FoodmartData", ["unknown", known["instance_name"]])
    assert data["values"] == [None, known["value"]]
    assert data["metric"] == "total_distance"
    assert published_data(published, "KrisLargeData", ["unknown"]) is None


def test_kris_compares_the_total_time_of_solutions_on_time(published):
    data = published_data(published, "KrisSmallDataCorrected", [])
    assert (data["metric"], data["on_time_only"]) == ("total_picking_time", True)
