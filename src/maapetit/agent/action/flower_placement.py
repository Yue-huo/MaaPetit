"""Fill empty map squares from a snapshot of the workbench layout."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from math import ceil, dist
import sys

from maa.custom_action import CustomAction

from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.file_io import write_json
from maapetit.agent.flower_vision import (
    Grid, Point, Stack, camera_moved, drop_visible, grid_near, hover_state, preview_center, vision_for,
)
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import TaskStopped
from maapetit.paths import app_root


class PlacementError(Exception):
    """A visual check failed. Leave the construction screen to the player."""


@dataclass(frozen=True)
class Target:
    name: str
    col: int
    row: int

    @property
    def label(self):
        return f"第 {self.row+1} 行第 {self.col+1} 列"


def inventory_counts(stacks, required: Counter[str] | None = None):
    """Overlapping pages repeat cards. A bud and a flowering plant are distinct stacks."""
    seen = {}
    uncertain = set()
    for stack in stacks:
        if required is not None and stack.name not in required:
            continue
        key = stack.name, stack.bud
        if not stack.count:
            uncertain.add(key)
        elif key in seen and seen[key] != stack.count:
            raise PlacementError(f"{stack.name}的两次库存读数不一致，请重新检测。")
        else:
            seen[key] = stack.count
    incomplete = {key[0] for key in uncertain if key not in seen}
    totals = Counter()
    for (name, _), count in seen.items():
        if name not in incomplete:
            totals[name] += count
    if required is not None:
        problems = []
        for name, need in required.items():
            have = totals[name]
            if name in incomplete:
                problems.append(f"{name}需 {need} 株，库存数量未读清")
            elif have < need:
                problems.append(f"{name}需 {need} 株，识别到 {have} 株，缺 {need-have} 株")
        if problems:
            raise PlacementError("库存核对未通过，整阵未摆放。" + "；".join(problems) + "。")
    return dict(totals)


def parse_targets(params, names) -> list[Target]:
    rows, cols, cells = (params.get(k) for k in ("rows", "cols", "cells"))
    if (type(rows) is not int or type(cols) is not int or min(rows, cols) < 1
            or not isinstance(cells, list) or len(cells) != rows * cols
            or any(c is not None and (not isinstance(c, str) or c not in names) for c in cells)):
        raise PlacementError("排阵数据或花色无效，请重新计算。")
    targets = [Target(c, i % cols, i // cols) for i, c in enumerate(cells) if isinstance(c, str)]
    if not targets:
        raise PlacementError("当前阵型没有需要摆放的花。")
    return targets


MAP_CENTER = (640, 256)  # Between the construction toolbar and inventory, in 1280×720.


def drag_point(point: Point) -> Point:
    """Keep a held flower away from the camera scroll zones in 1280×720."""
    x, y = point
    return max(60, min(1220, x)), max(50, min(670, y))


def reachable(center: Point, pointer: Point, grid: Grid) -> bool:
    # Leave room for cursor rounding and slight perspective at the map edges.
    return (abs(center[0]-pointer[0]) <= .38*grid.right[0]
            and abs(center[1]-pointer[1]) <= .38*grid.down[1])


def clear_of_controls(point: Point, pitch: float) -> bool:
    x, y = point
    top = max(24, round(pitch * .45)) if 390 <= x <= 875 else 110
    return 45 <= x <= 1160 and top <= y <= 488


def candidate_sites(grid: Grid, rows: int, cols: int, *, preview=False,
                    anchor: Point | None = None) -> Iterator[list[Point]]:
    """Enumerate complete layouts. The inventory and toolbar disappear during a drag."""
    pitch = grid.pitch
    radius = ceil((1280 if preview else 800) / min(pitch, grid.down[1]))
    margin = round(grid.down[1] * .5)
    visible: dict[Point, Point] = {}
    for row in range(-radius, radius + 1):
        for col in range(-radius, radius + 1):
            x, y = grid.point(col, row)
            if not reachable((x, y), drag_point((x, y)), grid):
                continue
            if preview:
                # Item name and load meter remain visible while dragging.
                if (y < 130 and x < 245) or (y < 85 and 890 <= x <= 1030):
                    continue
                if margin <= y < 720-margin:
                    visible[col, row] = (x, y)
            elif clear_of_controls((x, y), pitch):
                visible[col, row] = (x, y)

    def distance(origin):
        x, y = visible[origin]
        if anchor:
            return dist((x, y), anchor)
        u, v = grid.point(origin[0] + cols - 1, origin[1] + rows - 1)
        return dist(((x + u) / 2, (y + v) / 2), (640, 360) if preview else MAP_CENTER)

    if rows * cols > len(visible):
        return
    for left, top in sorted(visible, key=distance):
        if (left + cols - 1, top + rows - 1) not in visible:
            continue
        keys = [(left + c, top + r) for r in range(rows) for c in range(cols)]
        if all(k in visible for k in keys):
            yield [visible[k] for k in keys]


class FlowerPlacement:
    def __init__(self, rt: Runtime):
        self.rt = rt
        self.placed = 0
        self.skipped = 0
        self.preview_grid: Grid | None = None
        self.map_frame = None

    def log(self, message):
        self.rt.log(f"【自动摆阵】{message}")

    def capture(self):
        if self.rt.stopped:
            raise TaskStopped("已停止摆阵。")
        return self.rt.capture()

    def move(self, point, delay=.18):
        if not self.rt.move(*point):
            raise PlacementError("无法移动鼠标，请检查游戏窗口。")
        self.rt.sleep(delay)

    def click(self, point):
        if not self.rt.click(*point, post_delay=.55):
            raise PlacementError("点击失败，已停止操作。")

    def park(self, *, clear_grid=False):
        # The transparent area above the cards can still show grid lines. Hover below
        # the cards for an unobstructed comparison frame during map checks.
        self.move((640, 704) if clear_grid else (650, 580), .3)
        return self.capture()

    def grid(self, frame, cursor) -> Grid | None:
        return grid_near(frame, cursor, self.vision.sy, self.vision.sx)

    def wait_camera_icon(self, name, error):
        # The toolbar slides into view after the bottom bar. Retry recognition only.
        for attempt in range(6):
            if attempt:
                self.rt.sleep(.2)
            frame = self.capture()
            point = self.vision.button(frame, name)
            if point:
                return frame, point
        raise PlacementError(error)

    def reset_heading(self):
        self.log("正在通过画笔回正镜头。")
        frame, brush = self.wait_camera_icon("brush", "未识别到左上角的画笔，无法回正镜头。")
        self.check_bar(frame)
        self.click(brush)
        _, moon = self.wait_camera_icon("moon", "未识别到月亮图标，请返回「物品」后重试。")
        self.click(moon)
        self.select_flowers()

    def prepare_camera(self):
        self.reset_heading()
        self.log("正在检查俯视角度和镜头远近，请暂时松开鼠标。")
        for point in ((640, 320), MAP_CENTER):
            self.move(point, .25)
            if self.grid(self.capture(), point):
                break
        else:
            self.log("正在调整到俯视。")
            if not self.rt.swipe(640, 160, 640, 596, duration_ms=550, contact=1):
                raise PlacementError("未能调到俯视，请保持游戏在前台并松开鼠标后重试。")
        frame = self.park()
        selector = self.vision.button(frame, "selector")
        if not selector or not self.vision.button(frame, "plant"):
            raise PlacementError("无法识别右侧层数控件，请检查控件是否被遮挡后重试。")
        if not self.vision.button(frame, "ten"):
            self.log("正在调整到 10 层。")
            self.click(selector)
            x, y = selector
            if not self.vision.selector_open(self.capture(), selector):
                raise PlacementError("没有识别到层数选单，已停止。")
            if not self.rt.swipe(x-44, y, x-44, y+410, duration_ms=590, post_delay=.65):
                raise PlacementError("调整镜头远近失败。")
            frame = self.park()
            if not self.vision.button(frame, "ten"):
                raise PlacementError("未确认已切到 10 层，请检查右侧层数后重试。")

    def current_menu(self):
        # Moving away clears hover tooltips. Wait for the tab transition before deciding.
        frame = self.park()
        stage = self.vision.menu_stage(frame)
        if not stage:
            self.rt.sleep(.45)
            frame = self.capture()
            stage = self.vision.menu_stage(frame)
        if not stage:
            raise PlacementError("无法确认当前步骤，请展开星球建设的「物品」底栏。")
        return stage, frame

    def open_flowers(self, frame):
        if not self.vision.button(frame, "plant") and not self.vision.button(frame, "selector"):
            if not self.rt.ui.is_main_hud(frame):
                raise PlacementError("未识别到游戏主界面或星球建设，已停止操作。")
            self.log("已在主界面，正在进入星球建设。")
            if not self.rt.press_key("construction", post_delay=1.4):
                raise PlacementError("无法打开星球建设。")
        return self.select_flowers()

    def select_flowers(self):
        """Resume from the visible Items tab, including after the camera reset."""
        stage, frame = self.current_menu()
        if stage == "items":
            self.log("已在星球建设，正在打开「植物」。")
            self.click(self.vision.button(frame, "plant"))
            stage, frame = self.current_menu()
        if stage == "plants":
            self.log("已在「植物」，正在打开花卉栏。")
            self.click(self.vision.button(frame, "flower"))
            stage, frame = self.current_menu()
        if stage != "flowers":
            raise PlacementError("没有进入花卉栏，请检查游戏界面。")
        self.log("已确认花卉栏。")
        return frame

    def check_bar(self, frame):
        if not self.vision.flowers_open(frame) or not self.vision.button(frame, "plant"):
            raise PlacementError("未确认花卉栏，可能有拖放冲突。请检查游戏画面，未继续操作。")

    def check_camera(self, frame):
        if self.map_frame is not None and camera_moved(self.map_frame, frame):
            raise PlacementError("检测到镜头移动，原格位已失效。请重新定位后再摆放。")

    def locate_grid(self, anchor: Point | None = None) -> Grid:
        # A junction or a tall plant can obscure the first view of the grid.
        for point in (anchor, MAP_CENTER, (662, 278), (586, 308)):
            if point is None:
                continue
            self.move(point, .3)
            frame = self.capture()
            self.check_bar(frame)
            grid = self.grid(frame, point)
            if grid:
                return grid
        raise PlacementError("未识别到俯视粗网格，请检查镜头和物品栏。")

    def probe(self, base, expected: Point, *, searching=False):
        self.move(expected, .23)
        frame = self.capture()
        self.check_bar(frame)
        pointer = self.rt.cursor_position()
        if not pointer or dist(pointer, expected) > 5:
            raise PlacementError("鼠标没有停在目标格，请保持游戏在前台。")
        grid = self.grid(frame, expected)
        if not grid and searching:
            return expected, "unknown"
        if not grid or dist(grid.center, expected) > grid.pitch*.32:
            raise PlacementError("粗格位置无法确认，镜头可能已移动。")
        if not reachable(grid.center, drag_point(grid.center), grid):
            return grid.center, "unknown"
        return grid.center, hover_state(base, frame, grid)

    def lift(self, source: Stack):
        # Start vertically even if the destination is on the inventory row.
        x, y = drag_point(source.center)
        self.move((x, y-24), .06)
        self.move((x, y-120), .3)

    def preview_tile(self, point: Point) -> Point | None:
        assert self.preview_grid is not None
        cursor = drag_point(point)
        if not reachable(point, cursor, self.preview_grid):
            return None
        self.move(cursor, .2)
        for attempt in range(2):
            if attempt:
                self.rt.sleep(.15)
            frame = self.capture()
            pointer = self.rt.cursor_position()
            if not pointer or dist(pointer, cursor) > 5:
                raise PlacementError("鼠标偏离预览格，请保持游戏在前台。")
            if self.vision.flowers_open(frame):
                raise PlacementError("拖动预览已中断，请检查花卉栏。")
            self.check_camera(frame)
            center = preview_center(frame, point, self.preview_grid)
            if center and reachable(center, pointer, self.preview_grid):
                return center
        return None

    def search(self, sites, obstacles, inspect, *, occupied=()) -> list[Point] | None:
        # Reuse overlapping checks only during this search, before any drops.
        checked: dict[Point, Point | None] = {p: None for p in occupied}
        blocked = {i for i, value in enumerate(obstacles) if value}
        for site in sites:
            required = [p for i, p in enumerate(site) if i not in blocked]
            if any(p in checked and checked[p] is None for p in required):
                continue
            if not self.preview_grid:
                required.sort(key=lambda p: dist(p, MAP_CENTER))
            for point in required:
                if point not in checked:
                    checked[point] = inspect(point)
                if not checked[point]:
                    break
            else:
                return [checked.get(p) or p for p in site]
        return None

    def find_site(self, rows, cols, obstacles) -> list[Point]:
        self.log(f"正在寻找 {rows}×{cols} 空地，请松开鼠标。")
        base = self.park(clear_grid=True)
        self.map_frame = base
        self.preview_grid = None
        no_room = f"当前画面没有可确认的 {rows}×{cols} 空地，请换个视角或缩小阵型。尚未摆放。"
        occupied: set[Point] = set()
        anchor = None
        if max(rows, cols) >= 10:
            self.check_bar(base)
            pond = self.vision.button(base, "pond")
            anchor = (pond[0]+round(54*self.vision.sx), pond[1]+round(8*self.vision.sy)) if pond else None
            grid = self.locate_grid(anchor)
        else:
            grid = self.locate_grid()
            uncertain = False

            def hover(point):
                nonlocal uncertain
                center, state = self.probe(base, point, searching=True)
                if state == "occupied":
                    occupied.add(point)
                elif state == "unknown":
                    uncertain = True
                return center if state == "empty" else None

            site = self.search(candidate_sites(grid, rows, cols), obstacles, hover)
            if site:
                return site
            if occupied and not uncertain:
                raise PlacementError(no_room)
            # Ground patterns can hide the fine cross. Recheck on the same
            # lattice, retaining positive occupancy results from the hover pass.
            self.log("悬停未能确认整片空地，改用拖花预览复核。")
            base = self.park(clear_grid=True)
            self.check_bar(base)
            self.check_camera(base)

        self.preview_grid = grid
        sites = candidate_sites(grid, rows, cols, preview=True, anchor=anchor)
        first = next(sites, None)
        if first is None:
            raise PlacementError(no_room)
        stacks = [s for s in self.vision.stacks(base) if s.count]
        if not stacks:
            raise PlacementError("没有可用于检查空地的花卉卡片。")
        source = min(stacks, key=lambda s: abs(s.center[0]-640))
        self.log("正在按住花卉预览整阵空地，检查后会按 R 收回。")
        site = None

        def inspect_layout():
            nonlocal site
            self.lift(source)
            site = self.search(chain((first,), sites), obstacles, self.preview_tile, occupied=occupied)
            return False

        self.rt.drag_with_preview(drag_point(source.center), inspect_layout, cancel_key="stow_tool")
        frame = self.park(clear_grid=True)
        self.check_bar(frame)
        self.check_camera(frame)
        if not any((s.name, s.bud, s.count) == (source.name, source.bud, source.count)
                   for s in self.vision.stacks(frame)):
            raise PlacementError("未确认预览花卉已收回，请核对仓库和地图。")
        if site:
            return site
        raise PlacementError(no_room)

    def turn_page(self, frame, direction):
        self.check_bar(frame)
        progress = self.vision.page_progress(frame)
        if not progress:
            return None
        left, right = progress
        if (direction < 0 and left <= 39) or (direction > 0 and right >= 1240):
            return None
        # Only the flower row scrolls. Drag left to reveal later cards, right to rewind.
        # Keep both endpoints at the same height and leave several cards in common.
        centers = [(x+w//2, y+h//2) for x, y, w, h in self.vision.card_boxes(frame)]
        if not centers:
            raise PlacementError("未识别到完整花卡，无法翻页。")
        start, y = drag_point(min(centers, key=lambda p: abs(p[0] - (640 + direction*400))))
        end = 640 - direction*400
        if (start-end)*direction < 400:
            raise PlacementError("花卡位置无法确认，已停止翻页。")
        if not self.rt.swipe(start, y, end, y, contact=0, duration_ms=460, end_hold_ms=240, post_delay=.36):
            raise PlacementError("花卉栏翻页失败。")
        page = self.park()
        self.check_bar(page)
        moved = self.vision.page_progress(page)
        if not moved or (moved[0]-left)*direction < 3:
            raise PlacementError("花卉栏翻页后未检测到进度变化，请检查游戏画面。")
        return page

    def pages(self, frame):
        # Start at the visible page, rewind, then sweep with overlap for clipped cards.
        self.check_bar(frame)
        yield frame
        for direction in (-1, 1):
            for _ in range(22):
                page = self.turn_page(frame, direction)
                if page is None:
                    break
                yield page
                frame = page

    def read_inventory(self, frame, required: Counter[str] | None = None):
        stacks = (stack for page in self.pages(frame) for stack in self.vision.stacks(page))
        stock = inventory_counts(stacks, required)
        if self.rt.stopped:
            raise TaskStopped("已停止扫描。")
        return stock

    def scan(self, frame, scan_id):
        self.log("正在扫描花卉栏，合计各花色的花苞与花株。")
        stock = self.read_inventory(frame)
        if not stock:
            raise PlacementError("没有识别到可靠的花卉数量，未更新看板。")
        write_json(app_root() / "config" / "flower_scan.json", {"id": scan_id, "counts": stock})
        self.log(f"已识别 {len(stock)} 种花色，共 {sum(stock.values())} 株。")

    def find_stack(self, target, frame) -> Stack:
        for page in self.pages(frame):
            for stack in self.vision.stacks(page):
                if stack.name == target.name and stack.count:
                    return stack
        raise PlacementError(f"摆到{target.label}时未找到可用的{target.name}，请检查仓库数量。")

    def place(self, target, pos):
        base = self.park(clear_grid=True)
        self.check_camera(base)
        self.map_frame = base
        if self.preview_grid:
            source = self.find_stack(target, base)
            center = pos

            def confirm():
                self.lift(source)
                return self.preview_tile(pos) is not None

            if not self.rt.drag_with_preview(drag_point(source.center), confirm, cancel_key="stow_tool"):
                raise PlacementError(f"{target.label}未确认绿色可放框，已取消拖动。")
        else:
            center, state = self.probe(base, pos)
            if state != "empty":
                self.skipped += 1
                return
            # Reacquire the card because the list can shift after each placement.
            source = self.find_stack(target, self.capture())
            if not self.rt.swipe(*drag_point(source.center), *drag_point(center),
                                 duration_ms=560, end_hold_ms=350, post_delay=.55):
                raise PlacementError("花株拖放中断，请检查游戏。")
        self.check_bar(self.capture())
        # A new flower does not always highlight on hover. Keep the cursor off the
        # map and check the tile against its pre-drag image plus the same stack.
        covered = self.preview_grid is not None and not clear_of_controls(center, self.preview_grid.pitch)
        after = self.park(clear_grid=True)
        for attempt in range(2):
            if attempt:
                self.rt.sleep(.3)
                after = self.capture()
            self.check_bar(after)
            self.check_camera(after)
            current = next((s for s in self.vision.stacks(after)
                            if (s.name, s.bud) == (source.name, source.bud)), None)
            count = current.count if current else (0 if source.count == 1 else None)
            # When the HUD returns it can completely cover the target. In that
            # case the live green outline and a one-unit decrease must agree.
            visible = covered or drop_visible(base, after, center)
            if visible and source.count and count == source.count-1:
                self.placed += 1
                self.log(f"已补 {self.placed} 株，{target.label}放入{target.name}。")
                return
        tile = "已确认绿色可放框" if covered else "目标格已变化" if visible else "未见目标格变化"
        qty = count if count is not None else "未读到"
        kind = "花苞" if source.bud else "花株"
        raise PlacementError(f"{target.label}的{target.name}落位未确认，{tile}，"
                             f"{kind}库存 {source.count} → {qty}。未重试拖放，请核对该格。")

    def run(self, params):
        if sys.platform != "win32":
            raise PlacementError("请在 Windows 客户端运行。")
        frame = self.capture()
        self.vision = vision_for(self.rt.capture_vertical_scale, self.rt.capture_horizontal_scale)
        if params.get("mode") == "scan":
            self.scan(self.open_flowers(frame), params["scan_id"])
            return
        if params.get("mode") != "place":
            raise PlacementError("请从花朵工作台启动。")
        targets = parse_targets(params, self.vision.names)
        flowers = self.open_flowers(frame)
        required = Counter(t.name for t in targets)
        self.log(f"正在核对整阵所需的 {len(required)} 种花色，共 {len(targets)} 株。")
        self.read_inventory(flowers, required)
        self.log("整阵库存充足。")
        self.prepare_camera()
        sites = self.find_site(params["rows"], params["cols"], params.get("obstacles", []))
        self.log("已找到空地，正在按行摆放。请保持镜头不动。")
        for target in targets:
            self.place(target, sites[target.row * params["cols"] + target.col])
        self.log(f"完成，已补 {self.placed} 株，跳过已占用或不确定的 {self.skipped} 格。")


@agent_action("maapetit.flower_placement")
class FlowerPlacementAction(CustomAction):
    def run(self, context, argv) -> bool:
        placement = FlowerPlacement(Runtime(context))
        params = parse_custom_param(argv.custom_action_param)
        try:
            placement.run(params)
        except PlacementError as error:
            progress = (f" 已确认 {placement.placed} 株，跳过 {placement.skipped} 格。"
                        if placement.placed or placement.skipped else "")
            placement.log(f"已停止。{error}{progress}")
            return False
        return True
