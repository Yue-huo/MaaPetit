"""Cooking picker readings refresh individual levels without replacing the scan."""

import json

from maapetit.agent import cuisine_record as record
from maapetit.agent.backpack_record import INGREDIENTS, read_backpack


def test_unseen_levels_remain_unknown_until_read(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "_now", lambda: "2026-12-21T00:00:00Z")
    record.merge_inventory_levels("default", {"41002": {2: 8}, "30161": {0: 0}}, root=tmp_path)
    inventory = record.read_record("default", root=tmp_path)["inventory"]
    assert read_backpack(tmp_path, "default")["sections"][INGREDIENTS] == inventory
    assert not record.record_path("default", tmp_path).exists()
    assert inventory["coverage"] == "partial"
    assert "unresolved" not in inventory
    assert inventory["unread_levels"] == {"41002": [1, 3]}
    monkeypatch.setattr(record, "_now", lambda: "2026-12-22T00:00:00Z")
    record.merge_inventory_levels("default", {"41002": {1: 0}}, root=tmp_path)
    inventory = record.read_record("default", root=tmp_path)["inventory"]
    assert inventory["updated_at"] == "2026-12-22T00:00:00Z"
    assert inventory["unread_levels"] == {"41002": [3]}
    record.merge_inventory_levels("default", {"41002": {3: 2}}, root=tmp_path)
    inventory = record.read_record("default", root=tmp_path)["inventory"]
    assert "unresolved" not in inventory
    assert "unread_levels" not in inventory
    assert inventory["items"] == {"41002": [0, 8, 2], "30161": [0]}


def test_picker_moves_legacy_inventory_before_the_next_round_deducts_it(tmp_path):
    key = "CN:111222333"
    path = record.record_path(key, tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    legacy = {**record.empty_record(), "cooking_level": 7, "inventory": {"items": {"41002": [3, 4, 7]}}}
    path.write_text(json.dumps(legacy), encoding="utf-8")

    record.merge_inventory_levels(key, {"41002": {1: 12}}, root=tmp_path)
    own = json.loads(path.read_text(encoding="utf-8"))
    assert own["cooking_level"] == 7
    assert "inventory" not in own
    assert read_backpack(tmp_path, key)["sections"][INGREDIENTS]["items"]["41002"] == [12, 4, 7]

    record.consume_inventory(key, {"41002": {1: 2}}, root=tmp_path)
    assert record.read_record(key, tmp_path)["inventory"]["items"]["41002"] == [10, 4, 7]


def test_picker_preserves_other_levels_and_unrelated_unknowns(tmp_path):
    pending = [{"material": key, "rank": 0, "stars": 1, "count": None} for key in ("41002", "41019")]
    record.replace_inventory("default", {"41002": [0, 10, 8]}, unresolved=pending, root=tmp_path)
    record.merge_inventory_levels("default", {"41002": {1: 7}}, root=tmp_path)
    inventory = record.read_record("default", root=tmp_path)["inventory"]
    assert inventory["unresolved"] == pending[1:]
    assert inventory["items"]["41002"] == [7, 10, 8]


def test_partial_picker_preserves_carried_without_creating_scan_failures(tmp_path):
    record.replace_inventory("default", {"41002": [2, 7, 16]}, root=tmp_path)
    record.replace_inventory("default", {}, root=tmp_path, complete=False)
    record.merge_inventory_levels("default", {"41002": {1: 34}}, root=tmp_path)
    inventory = record.read_record("default", root=tmp_path)["inventory"]
    assert inventory["items"] == {"41002": [34, 0, 0]}
    assert inventory["carried"] == {"41002": [0, 7, 16]}
    assert "unresolved" not in inventory
    record.merge_inventory_levels("default", {"41002": {2: 0, 3: 0}}, root=tmp_path)
    inventory = record.read_record("default", root=tmp_path)["inventory"]
    assert not {"unread_levels", "carried", "carried_at"}.intersection(inventory)


def test_a_full_scan_already_knows_the_other_levels_are_zero(tmp_path):
    record.replace_inventory("default", {}, root=tmp_path)
    record.merge_inventory_levels("default", {"41002": {1: 3}}, root=tmp_path)
    inventory = record.read_record("default", root=tmp_path)["inventory"]
    assert inventory["items"]["41002"] == [3, 0, 0]
    assert not {"unread_levels", "unresolved", "coverage"}.intersection(inventory)


def test_a_partial_sum_never_replaces_the_previous_level(tmp_path, monkeypatch):
    from maapetit.agent.next.l3.cooking_slots import Survey
    from maapetit.agent.next.l4.cooking_auto_cook import Account

    monkeypatch.setattr(record, "_root", lambda root=None: tmp_path)
    account = Account(None)
    monkeypatch.setattr(account, "key", lambda: "default")
    pending = [{"material": "41002", "rank": 0, "stars": 1, "count": None}]
    for counts in ((7, None), (None, 7)):
        record.replace_inventory("default", {"41002": [42, 0, 0]}, root=tmp_path, unresolved=pending)
        stacks = ((1, 0, counts[0]), (1, 0, counts[1]), (2, 0, 8), (2, 0, 3))
        account.update_stock({"草鱼": Survey(3, stacks)}, lambda _: None)
        inventory = record.read_record("default", root=tmp_path)["inventory"]
        assert inventory["items"] == {"41002": [42, 11, 0]}
        assert inventory["unresolved"] == pending
