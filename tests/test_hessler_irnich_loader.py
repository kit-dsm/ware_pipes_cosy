"""The stock is raised only where it cannot influence the choice of a location."""

import pytest

from ware_ops_pipes.data_loaders import HesslerIrnichLoader

INSTANCE = """\
TYPE : Order_batching
PICKER_CAPACITY : 5
NUM_AISLES : 2
NUM_CELLS : 3
DEPOT_AISLE : 0
DEPOT_LOCATION : {depot}
DISTANCE_AISLE_TO_AISLE : 5
DISTANCE_CELL_TO_CELL : 1
DISTANCE_TOP_TO_CELL : 1.5
DISTANCE_BOTTOM_TO_CELL : 1.5
DISTANCE_TOP_OR_BOTTOM_TO_DEPOT : 0
ARTICLE_SECTION
NUM_ARTICLES : 2
ID 0 WEIGHT 1
ID 1 WEIGHT 1
SKU_SECTION
{skus}
ORDER_SECTION
NUM_ORDERS : 2
NUM_ARTICLES_IN_ORDER : 1
ID 0 QUANTITY 2
NUM_ARTICLES_IN_ORDER : 2
ID 0 QUANTITY 1
ID 1 QUANTITY 2
EOF
"""
ONE_LOCATION = ["ID 0 AISLE 0 CELL 0 QUANTITY 1 LEFT_RIGHT_HAND_SIDE left",
                "ID 1 AISLE 1 CELL 2 QUANTITY 9 LEFT_RIGHT_HAND_SIDE left"]
SEVERAL = [*ONE_LOCATION, "ID 0 AISLE 1 CELL 0 QUANTITY 2 LEFT_RIGHT_HAND_SIDE left"]


@pytest.mark.parametrize("depot", ["bottom", "top"])
@pytest.mark.parametrize(("skus", "stock"), [
    (ONE_LOCATION, [(0, 3), (1, 9)]), (SEVERAL, [(0, 1), (1, 9), (0, 2)])])
def test_stock_covers_the_orders_if_every_article_has_one_location(tmp_path, depot, skus, stock):
    path = tmp_path / "small.txt"
    path.write_text(INSTANCE.format(depot=depot, skus="\n".join(skus)))
    storage = HesslerIrnichLoader(tmp_path).load(path).storage
    assert [(location.article_id, location.amount) for location in storage.locations] == stock


def test_incomplete_files_raise_an_error(tmp_path):
    path = tmp_path / "small.txt"
    lines = INSTANCE.format(depot="bottom", skus="\n".join(ONE_LOCATION)).splitlines()
    loader = HesslerIrnichLoader(tmp_path)
    for i, line in enumerate(lines):
        path.write_text("\n".join(lines[:i]))
        with pytest.raises(ValueError, match="small.txt is incomplete"):
            loader.load(path)
        if line.startswith(("ID", "NUM_ARTICLES_IN_ORDER")) and "AISLE" not in line:
            path.write_text("\n".join(lines[:i] + lines[i + 1:]))
            with pytest.raises(ValueError, match="small.txt is incomplete"):
                loader.load(path)
