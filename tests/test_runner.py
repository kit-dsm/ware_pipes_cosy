from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards
from ware_ops_pipes.benchmark import WarehouseBenchmark
from ware_ops_pipes.pipelines.component_registry import build_component_registry


def test_instance_shards_are_deterministic_and_disjoint(monkeypatch, tmp_path):
    instances = [(f"instance-{index:03}", []) for index in reversed(range(120))]
    runner = WarehouseBenchmark.__new__(WarehouseBenchmark)
    runner.project_root = tmp_path
    runner.instance_set_name = "missing-local-manifest"
    monkeypatch.setenv("BENCHMARK_SAMPLE_SIZE", "100")
    monkeypatch.setenv("BENCHMARK_SHARD_COUNT", "10")

    shards = []
    for shard_index in range(10):
        monkeypatch.setenv("BENCHMARK_SHARD_INDEX", str(shard_index))
        shards.append(runner._select_instances(instances))

    names = [name for shard in shards for name, _ in shard]
    assert len(names) == 100
    assert len(set(names)) == 100
    assert set(names) == {f"instance-{index:03}" for index in range(100)}
    assert all(len(shard) == 10 for shard in shards)


def test_manifest_order_defines_nested_sample(monkeypatch, tmp_path):
    names = [f"instance-{index}" for index in range(10)]
    manifest_path = tmp_path / "samples.json"
    manifest_path.write_text(
        '{"sets":{"set-a":["instance-8","instance-2","instance-5"]}}',
        encoding="utf-8",
    )
    runner = WarehouseBenchmark.__new__(WarehouseBenchmark)
    runner.project_root = tmp_path
    runner.instance_set_name = "set-a"
    monkeypatch.setenv("BENCHMARK_SAMPLE_MANIFEST", str(manifest_path))
    monkeypatch.setenv("BENCHMARK_SAMPLE_SIZE", "2")
    monkeypatch.setenv("BENCHMARK_SHARD_COUNT", "1")
    monkeypatch.setenv("BENCHMARK_SHARD_INDEX", "0")

    assert [name for name, _ in runner._select_instances((n, []) for n in names)] == [
        "instance-8",
        "instance-2",
    ]


def test_configured_cards_generate_distinct_components():
    cards = load_packaged_algo_cards()
    registry = build_component_registry(cards)
    for name in ("LSBatchingNNFiFo", "LSBatchingSShapeFiFoOrderNr",
                 "ClarkAndWrightNN", "ClosestDepotMinDistanceSeedBatching"):
        assert registry[name].algorithm_card.algo_name == name
    assert registry["LSBatchingNNFiFo"] is not registry["LSBatchingSShapeFiFoOrderNr"]
    assert "LSBatching" not in registry
