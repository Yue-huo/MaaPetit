"""Per-account cooking record shared with the desktop client and the LAN web page.

The file layout, schema and lock mirror ``maapetit-account/src/cuisine.rs``:
``config/cuisine/CN/<uid>.json`` (``config/cuisine/default.json`` before an
account is known), guarded by ``config/cuisine/store.lock``. The ingredient inventory lives
in the account's backpack (``backpack_record``) under the same lock; the record read here
carries it as ``inventory``. This module is a side service: it never touches the game and
can be used by old and new code.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import unicodedata
from pathlib import Path
from typing import Any

from maapetit.agent.backpack_record import (
    INGREDIENTS,
    BackpackError,
    backpack_dir,
    read_backpack,
    write_section,
)
from maapetit.agent.cuisine_catalog import CuisineCatalog, load_catalog
from maapetit.agent.file_io import read_json, write_json
from maapetit.agent.runtime_paths import data_directory
from maapetit.paths import app_root

SCHEMA_VERSION = 1
_WINDOWS = os.name == "nt"
MAX_STARS = 3
MAX_COUNT = 999_999
MAX_MATERIALS = 4096
MAX_RANK = 3
MAX_NAME_LEN = 32
MAX_RECIPES = 1024
MAX_RECIPE_ID_LEN = 64
MAX_COOKING_LEVEL = 99
# Proficiency of an unlocked recipe: 0 待掌握 (never cooked), 1 入门, 2 掌握, 3 熟练, 4 完美.
PROFICIENCY_LEVELS = range(0, 5)


class CuisineRecordError(RuntimeError):
    """The record could not be read or written safely."""


def _root(root: Path | None) -> Path:
    return Path(root) if root is not None else data_directory(app_root())


def cuisine_dir(root: Path | None = None) -> Path:
    return _root(root) / "config" / "cuisine"


def normalize_account_key(key: object) -> str | None:
    """Return ``CN:<uid>`` for a valid key or bare UID, else ``None``."""
    raw = str(key or "").strip()
    uid = raw[3:] if raw.startswith("CN:") else raw
    if 6 <= len(uid) <= 32 and uid.isascii() and uid.isdigit():
        return f"CN:{uid}"
    return None


def record_path(key: str, root: Path | None = None) -> Path:
    if key.startswith("CN:"):
        return cuisine_dir(root) / "CN" / f"{key[3:]}.json"
    return cuisine_dir(root) / "default.json"


def _uid_files(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    keys = (normalize_account_key(path.stem) for path in directory.glob("*.json"))
    return sorted(key for key in keys if key)


def active_account_key(root: Path | None = None) -> str | None:
    """The account the client treats as current, as in ``cuisine.rs::active_key``."""
    base = _root(root)
    index = read_json(base / "config" / "accounts" / "index.json", default=None)
    if isinstance(index, dict):
        key = normalize_account_key(index.get("active_game_account"))
        if key:
            return key
    state = read_json(base / "config" / "account_state.json", default=None)
    if isinstance(state, dict):
        return normalize_account_key(state.get("current_uid"))
    return None


def default_account_key(root: Path | None = None) -> str:
    """Pick the record the client opens by default: active, else a known UID, else default."""
    active = active_account_key(root)
    if active:
        return active
    folders = (_root(root) / "config" / "accounts", cuisine_dir(root), backpack_dir(_root(root)))
    known = {key for folder in folders for key in _uid_files(folder / "CN")}
    return min(known) if known else "default"


# Material categories that 万象收藏 covers; forage and basic materials are not in it.
ALBUM_CATEGORIES = frozenset({"aquatic", "coastal", "crop", "flower"})


@dataclass(frozen=True)
class Collected:
    """Ingredients the handbook marks as collected, and the categories that list covers."""

    ids: frozenset[int]
    categories: frozenset[str]


def empty_record() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "cooking_level": None, "recipes": {}, "inventory": None,
            "collected": None, "updated_at": None}


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_own(key: str, root: Path | None) -> dict[str, Any]:
    """The record's own file. Its ``inventory`` is set only in a file written before the
    ingredients moved into the backpack."""
    path = record_path(key, root)
    if not path.exists():
        return empty_record()
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise CuisineRecordError("料理记录无法读取。") from error
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
        raise CuisineRecordError("料理记录格式无效。")
    return value


def _latest(*stamps: object) -> str | None:
    return max((stamp for stamp in stamps if isinstance(stamp, str)), default=None)


def read_record(key: str, root: Path | None = None) -> dict[str, Any]:
    """One account's cooking record, with its ingredients from the backpack as ``inventory``.

    The own file is read first: a write that moves the ingredients out of it fills the backpack
    before it drops them there, so a read in between finds them in one of the two."""
    record = _read_own(key, root)
    try:
        backpack = read_backpack(_root(root), key)
    except BackpackError as error:
        raise CuisineRecordError(str(error)) from error
    if INGREDIENTS in backpack["sections"]:
        record["inventory"] = backpack["sections"][INGREDIENTS]
        record["updated_at"] = _latest(record.get("updated_at"), backpack.get("updated_at"))
    return record


def _write_record(key: str, record: dict[str, Any], root: Path | None, *, inventory: bool = False) -> None:
    """Save a changed record under the store lock: the ingredients to the backpack when they are
    what changed, everything else to the record's own file. Ingredients still in the own file
    move to the backpack with the first write, whatever it changes."""
    moving = _read_own(key, root).get("inventory") is not None
    if inventory or moving:
        write_section(_root(root), key, INGREDIENTS, record.get("inventory"), record["updated_at"])
    if not inventory or moving:
        path = record_path(key, root)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {name: value for name, value in record.items() if name != "inventory"})


def _valid_material_id(material_id: object) -> bool:
    return isinstance(material_id, str) and material_id.isascii() and material_id.isdigit() and 0 < len(material_id) <= 10


def clean_inventory_items(items: Mapping[str, list[int]]) -> dict[str, list[int]]:
    """Validate the same limits as the Rust side so the client never rejects our file."""
    if len(items) > MAX_MATERIALS:
        raise CuisineRecordError("库存材料数量超出上限。")
    clean: dict[str, list[int]] = {}
    for material_id, counts in items.items():
        if not _valid_material_id(material_id):
            raise CuisineRecordError(f"材料编号无效：{material_id}")
        if not 1 <= len(counts) <= MAX_STARS or any(not 0 <= int(count) <= MAX_COUNT for count in counts):
            raise CuisineRecordError(f"材料数量无效：{material_id}")
        clean[material_id] = [int(count) for count in counts]
    return clean


def clean_unresolved(entries: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Stacks a scan saw but could not fully read, with the Rust side's limits.

    Each is ``{"rank", "stars", "count"}``: the background rank (None when even the stack was
    missed), the stars (0 when none were seen) and the count (None when unread). ``material``
    is set when the ingredient was named but its count not read; ``name`` when the name has
    no material id.
    """
    clean: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise CuisineRecordError("未识别格子的格式无效。")
        rank, stars, count = entry.get("rank"), entry.get("stars", 0), entry.get("count")
        material, name = entry.get("material"), entry.get("name")
        if rank is not None and not (isinstance(rank, int) and 0 <= rank <= MAX_RANK):
            raise CuisineRecordError("未识别格子的品质无效。")
        if not (isinstance(stars, int) and 0 <= stars <= MAX_STARS):
            raise CuisineRecordError("未识别格子的星级无效。")
        if count is not None and not (isinstance(count, int) and 0 <= count <= MAX_COUNT):
            raise CuisineRecordError("未识别格子的数量无效。")
        item: dict[str, Any] = {"rank": rank, "stars": stars, "count": count}
        if material is not None:
            if not _valid_material_id(material):
                raise CuisineRecordError(f"材料编号无效：{material}")
            item["material"] = material
        if name is not None:
            if not (isinstance(name, str) and 0 < len(name) <= MAX_NAME_LEN
                    and not any(unicodedata.category(ch) == "Cc" for ch in name)):
                raise CuisineRecordError("未识别格子的名字无效。")
            item["name"] = name
        clean.append(item)
    if len(clean) > MAX_MATERIALS:
        raise CuisineRecordError("未识别的格子过多。")
    return clean


def _counts(value: object) -> list[int] | None:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_STARS:
        return None
    counts = [count for count in value if isinstance(count, int) and 0 <= count <= MAX_COUNT]
    return counts if len(counts) == len(value) else None


def carried_counts(previous: object, items: Mapping[str, list[int]]) -> tuple[dict[str, list[int]], str | None]:
    """Counts a partial scan keeps from the record before, and the oldest time they were read.

    A star level this scan read a count for takes the new count. Every other level keeps its
    earlier count (including one carried by an earlier partial scan), so a part of the list
    this scan did not cover is not zeroed. The unread stacks of the earlier scan are not kept.
    """
    if not isinstance(previous, dict):
        return {}, None
    sources: list[tuple[object, object]] = [(previous.get("items"), previous.get("updated_at"))]
    if previous.get("coverage") == "partial":
        sources.append((previous.get("carried"), previous.get("carried_at")))
    carried: dict[str, list[int]] = {}
    stamps: set[str] = set()
    for counts_by_id, stamp in sources:
        if not isinstance(counts_by_id, dict):
            continue
        for material_id, value in counts_by_id.items():
            counts = _counts(value)
            if not isinstance(material_id, str) or not _valid_material_id(material_id) or counts is None:
                continue
            fresh = items.get(material_id)
            if fresh is not None and len(fresh) != len(counts):
                continue
            kept = carried.get(material_id, [0] * len(counts))
            if len(kept) != len(counts):
                continue
            changed = False
            for level, count in enumerate(counts):
                if count > 0 and not kept[level] and (fresh is None or not fresh[level]):
                    kept[level] = count
                    changed = True
            if changed:
                carried[material_id] = kept
                if isinstance(stamp, str):
                    stamps.add(stamp)
    return carried, min(stamps) if stamps else None


@contextmanager
def _store_lock(root: Path | None) -> Generator[None, None, None]:
    """Hold ``config/cuisine/store.lock`` the way ``cuisine.rs`` does, for one read and write.

    On Windows the Rust side's ``File::lock`` is a mandatory exclusive lock on the whole
    (empty) file, so nothing may touch the file's bytes before the lock is ours: this locks
    byte 0 at once (Windows locks past the end of a file) and never writes to it. ``LK_LOCK``
    retries for about 10 seconds; if the client holds the file longer, nothing is written
    and ``CuisineRecordError`` says why.
    """
    lock_path = cuisine_dir(root) / "store.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        handle.seek(0)
        if _WINDOWS:
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            except OSError as error:
                raise CuisineRecordError("料理记录被客户端占用，等了约 10 秒仍未释放，这次没有写入。") from error
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if _WINDOWS:
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def replace_inventory(key: str, items: Mapping[str, list[int]], *, root: Path | None = None,
                      source: str = "scan", unresolved: Iterable[Mapping[str, Any]] = (),
                      complete: bool = True) -> dict[str, Any]:
    """Write a new inventory into one account's backpack. The cooking record stays untouched.

    ``items`` are the counts read; ``unresolved`` the stacks seen but not fully read (kept so
    the client shows them as unknown, never as none). A ``complete`` scan covered the whole
    list and replaces the inventory. Otherwise the record is marked ``"coverage": "partial"``
    and levels the scan did not read keep their earlier counts under ``carried``.
    Old records without these fields read as complete with nothing unresolved.
    """
    clean = clean_inventory_items(items)
    pending = clean_unresolved(unresolved)
    with _store_lock(root):
        record = read_record(key, root)
        stamp = _now()
        inventory: dict[str, Any] = {"items": clean, "source": source, "updated_at": stamp}
        if pending:
            inventory["unresolved"] = pending
        if not complete:
            inventory["coverage"] = "partial"
            carried, carried_at = carried_counts(record.get("inventory"), clean)
            if carried:
                inventory["carried"] = carried
                inventory["carried_at"] = carried_at
        record["inventory"] = inventory
        record["updated_at"] = stamp
        _write_record(key, record, root, inventory=True)
    return record


def merge_inventory_levels(key: str, readings: Mapping[str, Mapping[int, int]], *, root: Path | None = None) -> None:
    """Refresh just the levels read in a cooking picker, without replacing a full scan.

    Level 0 means a material without stars. A new account gets a partial inventory.
    Unseen levels keep their counts, including any older carried levels.
    """
    if not readings:
        return
    with _store_lock(root):
        record = read_record(key, root)
        stamp = _now()
        inventory: dict[str, Any] | None = record.get("inventory")
        if inventory is None:
            inventory = {"items": {}, "coverage": "partial", "source": "scan", "updated_at": stamp}
            record["inventory"] = inventory
        if not isinstance(inventory, dict):
            raise CuisineRecordError("库存记录格式无效。")
        items = inventory.get("items")
        carried = inventory.get("carried", {})
        if not isinstance(items, dict) or not isinstance(carried, dict):
            raise CuisineRecordError("库存记录格式无效。")
        pending = clean_unresolved(inventory.get("unresolved", ()))
        unread = inventory.get("unread_levels", {})
        if not isinstance(unread, dict):
            raise CuisineRecordError("库存未盘点星级格式无效。")
        for material, levels in readings.items():
            expected = {0} if 0 in levels else set(range(1, MAX_STARS + 1))
            size = len(expected)
            counts = _counts(items.get(material))
            older = _counts(carried.get(material))
            if not levels or not expected.issuperset(levels) or (material in items and
                    (counts is None or len(counts) != size)):
                raise CuisineRecordError("库存星级与食材不匹配。")
            # Only real scan failures belong in unresolved. Full scans confirm absent
            # materials as zero. Partial picker rows need a separate presence marker.
            pending = [entry for entry in pending if entry.get("material") != material
                       or (entry["stars"] not in levels and levels.keys() != expected)]
            missing = set(unread.get(material, ()))
            if counts is None:
                counts = [0] * size
                if inventory.get("coverage") == "partial":
                    missing = expected.copy()
            missing.difference_update(levels)
            if missing:
                unread[material] = sorted(missing)
            else:
                unread.pop(material, None)
            for level, count in levels.items():
                index = level - 1 if level else 0
                counts[index] = count
                if older and len(older) == size:
                    older[index] = 0
            items[material] = counts
            if older is not None:
                if any(older):
                    carried[material] = older
                else:
                    carried.pop(material, None)
        inventory["items"] = clean_inventory_items(items)
        if unread:
            inventory["unread_levels"] = unread
        else:
            inventory.pop("unread_levels", None)
        if pending:
            inventory["unresolved"] = pending
        else:
            inventory.pop("unresolved", None)
        if not carried:
            inventory.pop("carried", None)
            inventory.pop("carried_at", None)
        inventory["updated_at"] = stamp
        record["updated_at"] = stamp
        _write_record(key, record, root, inventory=True)


def consume_inventory(key: str, used: Mapping[str, Mapping[int, int]], *, root: Path | None = None) -> list[str]:
    """Take what cooking used off one account's inventory, under the store lock.

    ``used`` maps a material id to units by star level: 1 to 3 for a known level, 0 when the
    level is not known, taken from the lowest level that has some. A count never goes below 0:
    a known level short of what was used is set to 0 and nothing more is taken (the record was
    older than the game). A material the inventory has no count for is left out and returned.
    The inventory keeps its source and its read time: the counts are still the scan's, less what
    this account cooked since."""
    missing: list[str] = []
    with _store_lock(root):
        record = read_record(key, root)
        inventory = record.get("inventory")
        if not isinstance(inventory, dict) or not isinstance(inventory.get("items"), dict):
            return list(used)
        items = inventory["items"]
        carried = inventory.get("carried")
        carried = carried if isinstance(carried, dict) else {}
        for material_id, by_level in used.items():
            table = items if material_id in items else carried if material_id in carried else None
            counts = _counts(table.get(material_id)) if table is not None else None
            if table is None or counts is None:
                missing.append(material_id)
                continue
            for level, units in sorted(by_level.items(), key=lambda pair: pair[0] == 0):
                if level and len(counts) == MAX_STARS and 1 <= level <= MAX_STARS:
                    counts[level - 1] = max(0, counts[level - 1] - units)
                    continue
                for index, have in enumerate(counts):
                    take = min(units, have)
                    counts[index] -= take
                    units -= take
            table[material_id] = counts
        if len(missing) == len(used):
            return missing  # nothing to take off: the record stays as it was, unwritten
        record["updated_at"] = _now()
        _write_record(key, record, root, inventory=True)
    return missing


def read_collected(key: str, root: Path | None = None) -> Collected | None:
    """The account's collected ingredients, written by the client after 同步万象收藏; None when unknown."""
    try:
        collected = read_record(key, root).get("collected")
    except CuisineRecordError:
        return None
    if not isinstance(collected, dict):
        return None
    items, categories = collected.get("items"), collected.get("categories")
    if not isinstance(items, list) or not isinstance(categories, list):
        return None
    ids = frozenset(int(item) for item in items if isinstance(item, str) and item.isascii() and item.isdigit())
    covered = frozenset(category for category in categories if category in ALBUM_CATEGORIES)
    return Collected(ids, covered) if covered else None


def _valid_recipe_id(name: str) -> bool:
    # Same as Rust valid_recipe_id: non-empty, at most 64 bytes, no control characters.
    return bool(name) and len(name.encode("utf-8")) <= MAX_RECIPE_ID_LEN and not any(
        unicodedata.category(ch) == "Cc" for ch in name)


def apply_recipe_scan(key: str, unlocked: Mapping[str, int | None], locked: Iterable[str],
                      cooking_level: int | None, *, root: Path | None = None) -> dict[str, Any]:
    """Write a recipe-list scan into one account's record, with the Rust side's rules.

    ``unlocked`` maps a recipe id to its proficiency; None keeps the recorded tier of a recipe
    that was already unlocked. ``locked`` recipes are recorded as locked. Other recipes,
    the inventory and the collected list stay untouched.
    """
    for name, tier in unlocked.items():
        if not _valid_recipe_id(name) or (tier is not None and tier not in PROFICIENCY_LEVELS):
            raise CuisineRecordError(f"菜谱状态无效：{name}")
    locked = [name for name in locked if name not in unlocked]
    if any(not _valid_recipe_id(name) for name in locked):
        raise CuisineRecordError("菜谱编号无效。")
    if cooking_level is not None and not 1 <= cooking_level <= MAX_COOKING_LEVEL:
        cooking_level = None
    with _store_lock(root):
        record = read_record(key, root)
        recipes = record.get("recipes")
        if not isinstance(recipes, dict):
            raise CuisineRecordError("料理记录格式无效。")
        stamp = _now()
        for name, tier in unlocked.items():
            if tier is None:
                old = recipes.get(name)
                keep = isinstance(old, dict) and old.get("state") == "unlocked" and old.get("proficiency") in PROFICIENCY_LEVELS
                tier = old["proficiency"] if keep and isinstance(old, dict) else None
            recipes[name] = {"state": "unlocked", "proficiency": tier, "source": "scan", "updated_at": stamp}
        for name in locked:
            recipes[name] = {"state": "locked", "proficiency": None, "source": "scan", "updated_at": stamp}
        if len(recipes) > MAX_RECIPES:
            raise CuisineRecordError("料理记录条目过多。")
        if cooking_level is not None:
            record["cooking_level"] = cooking_level
        record["updated_at"] = stamp
        _write_record(key, record, root)
    return record


def mark_unlocked(key: str, names: Iterable[str], *, explored: bool = False,
                  root: Path | None = None) -> dict[str, Any]:
    """Record recipes the game was just seen to have learned (a first cook, or 开始烹饪 on the
    selected card). A recorded tier of 入门 or above is kept; 待掌握 (never cooked) no longer
    holds, so it becomes unknown. ``explored``: a first cook just taught them, so the tier is
    入门 and the handbook has them collected (added to ``collected_recipes`` when the record
    keeps that list; a record that never had one stays unrecorded, since one entry would read as
    the only collected dish). Everything else in the record stays untouched."""
    names = list(dict.fromkeys(names))
    if any(not _valid_recipe_id(name) for name in names):
        raise CuisineRecordError("菜谱编号无效。")
    with _store_lock(root):
        record = read_record(key, root)
        recipes = record.get("recipes")
        if not isinstance(recipes, dict):
            raise CuisineRecordError("料理记录格式无效。")
        stamp = _now()
        for name in names:
            old = recipes.get(name)
            tier = old.get("proficiency") if isinstance(old, dict) and old.get("state") == "unlocked" else None
            tier = tier if tier in PROFICIENCY_LEVELS and tier != 0 else None
            if explored:
                tier = 1  # 入门: the first cook
            recipes[name] = {"state": "unlocked", "proficiency": tier, "source": "scan", "updated_at": stamp}
        if len(recipes) > MAX_RECIPES:
            raise CuisineRecordError("料理记录条目过多。")
        collected = record.get("collected_recipes")
        if explored and isinstance(collected, dict) and isinstance(collected.get("items"), list):
            items = sorted({*(item for item in collected["items"] if isinstance(item, str)), *names})
            if len(items) > MAX_RECIPES:
                raise CuisineRecordError("料理记录条目过多。")
            record["collected_recipes"] = {"items": items, "updated_at": stamp}
        record["updated_at"] = stamp
        _write_record(key, record, root)
    return record


def mark_collected(key: str, names: Iterable[str], *, root: Path | None = None) -> bool:
    """Add dishes a first cook just taught to the handbook collection (``collected_recipes``),
    for dishes the recipe list does not show (free cooking only), whose record has no state or
    proficiency. False, and nothing written, when the record keeps no collection yet: one entry
    would read as the only collected dish."""
    names = list(dict.fromkeys(names))
    if any(not _valid_recipe_id(name) for name in names):
        raise CuisineRecordError("菜谱编号无效。")
    with _store_lock(root):
        record = read_record(key, root)
        collected = record.get("collected_recipes")
        if not (isinstance(collected, dict) and isinstance(collected.get("items"), list)):
            return False
        items = sorted({*(item for item in collected["items"] if isinstance(item, str)), *names})
        if len(items) > MAX_RECIPES:
            raise CuisineRecordError("料理记录条目过多。")
        stamp = _now()
        record["collected_recipes"] = {"items": items, "updated_at": stamp}
        record["updated_at"] = stamp
        _write_record(key, record, root)
    return True


class MaterialIndex:
    """Ingredient name and background rank to material id, from the game catalog's materials."""

    def __init__(self, items: list[dict[str, Any]]):
        self._by_name: dict[str, list[tuple[int, int, str]]] = {}
        for item in items:
            self._by_name.setdefault(str(item["name"]), []).append(
                (int(item["id"]), int(item.get("quality", 0)), str(item.get("category", "")))
            )

    @classmethod
    def load(cls, catalog: CuisineCatalog | None = None) -> "MaterialIndex":
        """From the game catalog (the bundled one by default)."""
        materials = (catalog or load_catalog()).materials.values()
        return cls([{"id": material.id, "name": material.name, "quality": material.quality,
                     "category": material.category} for material in materials])

    def candidates(self, collected: Collected | None = None) -> dict[int, frozenset[str]]:
        """Names a stack of each background rank can be: the same quality, and collected
        when the handbook covers the category (an uncollected ingredient cannot be in the bag)."""
        by_rank: dict[int, set[str]] = {}
        for name, entries in self._by_name.items():
            for material_id, quality, category in entries:
                if collected and category in collected.categories and material_id not in collected.ids:
                    continue
                by_rank.setdefault(quality, set()).add(name)
        return {rank: frozenset(names) for rank, names in by_rank.items()}

    def materials(self, name: str) -> list[tuple[int, int]]:
        """Every material with this name, as (id, background rank)."""
        return [(material_id, quality) for material_id, quality, _ in self._by_name.get(name, [])]

    def material_id(self, name: str, rank: int) -> int | None:
        """The material with this name; a duplicate name (竹子) is told apart by its background rank."""
        entries = self._by_name.get(name, [])
        if len(entries) == 1:
            return entries[0][0]
        matching = [entry for entry in entries if entry[1] == rank]
        return matching[0][0] if len(matching) == 1 else None
