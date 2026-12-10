"""Factory-generated tasks remain addressable in a fresh Python process."""

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards

from ware_ops_pipes.pipelines.component_registry import build_component_registry


def test_configured_components_can_be_unpickled_in_fresh_process():
    registry = build_component_registry(load_packaged_algo_cards())
    names = ("LSBatchingSShapeFiFoOrderNr", "ClarkAndWrightSShape",
             "ClosestDepotMinDistanceSeedBatching")
    components = {name: registry[name] for name in names}
    root = Path(__file__).parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(root / "src"), environment.get("PYTHONPATH")))
    )
    result = subprocess.run(
        [sys.executable, "-c",
         "import json, pickle, sys; "
         "from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards; "
         "from ware_ops_pipes.pipelines.component_registry import build_component_registry; "
         "build_component_registry(load_packaged_algo_cards()); "
         "classes = pickle.loads(sys.stdin.buffer.read()); "
         "print(json.dumps({name: cls.__name__ for name, cls in classes.items()}))"],
        input=pickle.dumps(components), capture_output=True, check=True,
        env=environment,
    )
    assert json.loads(result.stdout) == {name: name for name in names}
