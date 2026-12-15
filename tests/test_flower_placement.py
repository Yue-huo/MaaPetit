from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from maapetit.agent.action import flower_placement as action
from maapetit.agent.action.flower_placement import (
    MAP_CENTER, FlowerPlacement, PlacementError, Target, candidate_sites, drag_point, inventory_counts,
    parse_targets,
)
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.flower_vision import (
    FlowerVision, Grid, Stack, camera_moved, drop_visible, grid_near, hover_state, preview_center,
)
from maapetit.agent.task_control import TaskStopped


def stack(count, bud=True, name="白百合"):
    return Stack(name, bud, count, (69, 650))


def test_scan_counts_each_growth_stage_once_even_on_overlapping_pages():
    assert inventory_counts([stack(34), stack(20, False), stack(34)]) == {"白百合": 54}
    assert inventory_counts([stack(None), stack(20, False)]) == {}
    assert inventory_counts([stack(None), stack(20, False), stack(34)]) == {"白百合": 54}
    with pytest.raises(PlacementError):
        inventory_counts([stack(34), stack(33)])


def test_inventory_assets_and_card_recognition():
    vision = FlowerVision()
    assert len(vision.names) == len(set(vision.names)) == 93
    assert vision.icons.shape[0] == 186
    assert set(vision.ui["labels"]) == set(range(10))
    assert vision.stacks(np.zeros((720, 1280, 3), np.uint8)) == []


def test_stock_ending_in_narrow_one_on_wide_card():
    vision = FlowerVision()
    tile = np.full((80, 80, 3), (75, 83, 90), np.uint8)
    for label, x, w in [(3, 47, 7), (1, 58, 5)]:
        digit = vision.ui["digits"][vision.ui["labels"] == label][0]
        resized = cv2.resize(digit, (w, 12), interpolation=cv2.INTER_AREA)
        tile[58:70, x:x+w] = resized[:, :, None]
    assert vision._count(tile) == 31


def inventory_page(left, *, sy=1., cards=True):
    frame = np.zeros((720, 1280, 3), np.uint8)
    if cards:
        for x in (203, 985):
            frame[610:690, x:x+80] = (75, 83, 90)
    frame[699:709, left:left+630] = (120, 134, 140)
    # Text touching the right end of the bar must not change its measured height.
    frame[707:716, 1200:1205] = (120, 134, 140)
    if sy != 1.:
        height = round(230*sy)
        frame[-height:] = cv2.resize(frame[490:], (1280, height), interpolation=cv2.INTER_AREA)
    return frame


@pytest.mark.parametrize("sy", [1., .9])
def test_page_progress_only_informs_horizontal_left_mouse_drags_on_cards(sy):
    rt = Mock(stopped=False)
    run = FlowerPlacement(rt)
    run.vision = FlowerVision(sy)
    run.check_bar = Mock()
    first, last = inventory_page(35, sy=sy), inventory_page(615, sy=sy)
    assert run.vision.page_progress(last) == (615, 1245)
    run.park = Mock(side_effect=[last, first])
    assert run.turn_page(first, -1) is None
    assert run.turn_page(first, 1) is last
    assert run.turn_page(last, 1) is None
    assert run.turn_page(last, -1) is first
    assert rt.swipe.call_count == 2
    for call, start, end in zip(rt.swipe.call_args_list, [1025, 243], [240, 1040]):
        x, y, tx, ty = call.args
        assert (x, tx) == (start, end)
        assert y == ty == 720 - round(70*sy)
        assert call.kwargs["contact"] == 0


def test_failed_page_turn_does_not_sync_partial_counts(monkeypatch):
    save = Mock()
    monkeypatch.setattr(action, "write_json", save)
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = FlowerVision()
    run.check_bar = Mock()
    run.vision.stacks = Mock(return_value=[stack(6)])
    first = inventory_page(35)
    run.park = Mock(return_value=first)
    with pytest.raises(PlacementError, match="进度变化"):
        run.scan(first, "scan")
    save.assert_not_called()
    run.rt.swipe.assert_called_once()


def test_page_turn_never_drags_indicator_when_cards_are_missing():
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = FlowerVision()
    run.check_bar = Mock()
    with pytest.raises(PlacementError, match="花卡"):
        run.turn_page(inventory_page(35, cards=False), 1)
    run.rt.swipe.assert_not_called()


def test_placement_preserves_empty_first_row_and_obstacles():
    params = dict(rows=2, cols=2, cells=[None, None, "白百合", None])
    assert parse_targets(params, ["白百合"]) == [Target("白百合", 0, 1)]
    with pytest.raises(PlacementError):
        parse_targets(params, ["红冰凌花"])
    with pytest.raises(PlacementError):
        parse_targets({**params, "rows": 3}, ["白百合"])


def lattice(step, rotation, vertical):
    img = np.full((720, 1280, 3), (90, 95, 16), np.uint8)
    cx, cy = 640, 360
    for j in range(-4, 5):
        for k in range(-4, 5):
            x, y = int(cx+(j-.5)*step), int(cy+(k-.5)*step)
            for dx, color in [(0, (183, 171, 164)), (step//2, (125, 122, 66))]:
                cv2.line(img, (x+dx, y), (x+dx, y+step), color, 1)
                cv2.line(img, (x, y+dx), (x+step, y+dx), color, 1)
            pts = np.int32([[x-6, y], [x, y+6], [x+6, y], [x, y-6]])
            cv2.fillConvexPoly(img, pts, (183, 171, 164))
    matrix = cv2.getRotationMatrix2D((cx, cy), rotation, 1.)
    matrix[1] *= vertical
    matrix[1, 2] += cy*(1-vertical)
    return cv2.warpAffine(img, matrix, (1280, 720))


@pytest.mark.parametrize("step,rotation,sy", [(52, 0, 1.), (52, 7, .90), (76, -6, 1.)])
def test_coarse_grid_rejects_half_steps_and_tracks_rotation(step, rotation, sy):
    origin = (640, 360)
    grid = grid_near(lattice(step, rotation, sy), origin, sy)
    assert grid is not None
    assert grid.center == pytest.approx(origin, abs=2)
    assert grid.pitch == pytest.approx(step, abs=2)
    assert grid.point(2, 0)[1] == pytest.approx(360-2*step*np.sin(np.radians(rotation))*sy, abs=3)


def test_missing_or_oblique_grid_not_accepted():
    assert grid_near(np.zeros((720, 1280, 3), np.uint8), (640, 360)) is None
    assert grid_near(lattice(76, 0, .65), (640, 360)) is None


def test_hover_distinguishes_full_highlight_from_thin_cross_and_stale_image():
    grid = Grid((80, 80), (52., 0.), (0., 52.))
    base = np.zeros((160, 160, 3), np.uint8)
    hover = base.copy()
    assert hover_state(base, hover, grid) == "unknown"
    hover[79:81, :] = 35
    hover[:, 79:81] = 35
    assert hover_state(base, hover, grid) == "empty"
    hover[55:106, 55:106] = 110
    assert hover_state(base, hover, grid) == "occupied"


def test_only_scan_skips_site_search_and_camera_and_writes_one_snapshot(monkeypatch):
    monkeypatch.setattr(action, "sys", SimpleNamespace(platform="win32"))
    save = Mock()
    monkeypatch.setattr(action, "write_json", save)
    rt = Mock(stopped=False, capture_vertical_scale=1., capture_horizontal_scale=1.)
    run = FlowerPlacement(rt)
    run.open_flowers = Mock(return_value="first")
    run.prepare_camera = Mock()
    run.find_site = Mock()
    run.pages = Mock(return_value=["first", "second"])
    vision = Mock()
    vision.stacks.side_effect = [[stack(20, False)], [stack(20, False), stack(34)]]
    monkeypatch.setattr(action, "vision_for", lambda *_: vision)
    run.run({"mode": "scan", "scan_id": "test"})
    run.prepare_camera.assert_not_called()
    assert save.call_args.args[1] == {"id": "test", "counts": {"白百合": 54}}
    rt.swipe.assert_not_called()
    rt.cursor_position.assert_not_called()
    run.find_site.assert_not_called()


def layout_with_inventory(monkeypatch, pages):
    monkeypatch.setattr(action, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(action, "write_json", Mock())
    vision = Mock(names=["白百合", "黄百合", "青百合"])
    vision.stacks.side_effect = pages
    monkeypatch.setattr(action, "vision_for", lambda *_: vision)
    run = FlowerPlacement(Mock(stopped=False, capture_vertical_scale=1., capture_horizontal_scale=1.))
    run.open_flowers = Mock(return_value="flowers")
    run.pages = Mock(return_value=range(len(pages)))
    run.prepare_camera = Mock()
    run.find_site = Mock(return_value=[(100 + i*52, 200) for i in range(6)])
    run.place = Mock()
    return run


def test_shortage_in_later_cells_blocks_whole_layout_and_reports_each_color(monkeypatch):
    run = layout_with_inventory(monkeypatch, [
        [stack(8), stack(1, name="黄百合")], [stack(1, name="黄百合")],
    ])
    with pytest.raises(PlacementError) as error:
        run.run(dict(mode="place", rows=2, cols=3,
                     cells=["白百合", None, "黄百合", "白百合", "黄百合", "青百合"]))
    assert "黄百合需 2 株，识别到 1 株，缺 1 株" in str(error.value)
    assert "青百合需 1 株，识别到 0 株，缺 1 株" in str(error.value)
    assert "白百合" not in str(error.value)
    run.prepare_camera.assert_not_called()
    run.find_site.assert_not_called()
    run.place.assert_not_called()
    action.write_json.assert_not_called()


@pytest.mark.parametrize("pages", [
    [[]], [[stack(None)]], [[stack(1)], [stack(2)]],
])
def test_unconfirmed_stock_never_starts_placement(monkeypatch, pages):
    run = layout_with_inventory(monkeypatch, pages)
    with pytest.raises(PlacementError, match="白百合"):
        run.run(dict(mode="place", rows=1, cols=1, cells=["白百合"]))
    run.place.assert_not_called()
    run.find_site.assert_not_called()
    action.write_json.assert_not_called()


def test_exact_combined_stock_allows_placement_without_changing_board(monkeypatch):
    run = layout_with_inventory(monkeypatch, [
        [stack(1), stack(2, name="青百合")],
        [stack(1), stack(1, False), stack(1, name="黄百合"), stack(3, name="青百合")],
    ])
    run.run(dict(mode="place", rows=1, cols=4,
                 cells=["白百合", None, "黄百合", "白百合"]))
    run.prepare_camera.assert_called_once()
    run.find_site.assert_called_once()
    assert [call.args[0].name for call in run.place.call_args_list] == ["白百合", "黄百合", "白百合"]
    action.write_json.assert_not_called()


@pytest.mark.parametrize(("start", "key_presses", "clicks"), [
    ("hud", 1, [(800, 560), (265, 578)]),
    ("items", 0, [(800, 560), (265, 578)]),
    ("plants", 0, [(265, 578)]),
    ("flowers", 0, []),
])
def test_resume_at_visible_menu_without_toggling_completed_steps(start, key_presses, clicks):
    rt = Mock(stopped=False)
    rt.ui.is_main_hud.side_effect = lambda frame: frame == "hud"
    run = FlowerPlacement(rt)
    run.vision = Mock()
    run.vision.button.side_effect = lambda frame, name: None if frame == "hud" else (
        (800, 560) if name == "plant" else (265, 578))
    run.vision.menu_stage.side_effect = lambda frame: frame
    stages = ["items", "plants", "flowers"]
    run.park = Mock(side_effect=stages if start == "hud" else stages[stages.index(start):])
    assert run.open_flowers(start) == "flowers"
    assert rt.press_key.call_count == key_presses
    assert [call.args for call in rt.click.call_args_list] == clicks
    rt.swipe.assert_not_called()


def test_unrecognized_screen_never_toggles_construction():
    rt = Mock(stopped=False)
    rt.ui.is_main_hud.return_value = False
    run = FlowerPlacement(rt)
    run.vision = FlowerVision()
    with pytest.raises(PlacementError, match="主界面"):
        run.open_flowers(np.zeros((720, 1280, 3), np.uint8))
    rt.press_key.assert_not_called()
    rt.click.assert_not_called()
    rt.swipe.assert_not_called()


@pytest.mark.parametrize("sy", [1., .9])
@pytest.mark.parametrize(("icon", "x"), [("brush", 155), ("moon", 62), ("pond", 331)])
def test_camera_icon_matches_only_in_the_toolbar(icon, x, sy):
    vision = FlowerVision(sy)
    frame = np.zeros((720, 1280, 3), np.uint8)
    tile = cv2.resize(vision.ui[icon], None, fx=1., fy=sy, interpolation=cv2.INTER_AREA)
    h, w = tile.shape[:2]
    frame[250:250+h, x:x+w] = tile
    assert vision.button(frame, icon) is None
    frame[20:20+h, x:x+w] = tile
    assert vision.button(frame, icon) == (x+w//2, 20+h//2)
    assert vision.button(frame, "moon" if icon == "brush" else "brush") is None


@pytest.mark.parametrize(("returned", "reopen"), [
    ("items", [(800, 560), (265, 578)]),
    ("plants", [(265, 578)]),
    ("flowers", []),
])
def test_reset_heading_clicks_once_per_icon_then_restores_flower_list(returned, reopen):
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock()
    run.rt.capture.side_effect = ["sliding", "before", "animating", "paint"]
    buttons = {"brush": (175, 37), "moon": (80, 39), "plant": (800, 560), "flower": (265, 578)}
    run.vision.button.side_effect = lambda frame, name: (
        None if frame in ("sliding", "animating") else buttons.get(name)
    )
    stages = ["items", "plants", "flowers"]
    run.park = Mock(side_effect=stages[stages.index(returned):])
    run.vision.menu_stage.side_effect = lambda frame: frame
    run.reset_heading()
    assert [call.args for call in run.rt.click.call_args_list] == [(175, 37), (80, 39), *reopen]
    run.rt.press_key.assert_not_called()
    run.rt.swipe.assert_not_called()


@pytest.mark.parametrize(("missing", "message", "clicks"), [
    ("brush", "画笔", 0), ("moon", "月亮", 1), ("items", "无法确认当前步骤", 2),
])
def test_unconfirmed_reset_stops_before_camera_drag_or_placement(missing, message, clicks):
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock()
    run.vision.button.side_effect = lambda _, name: None if name == missing else (175, 37)
    run.vision.menu_stage.return_value = None
    run.grid = Mock()
    with pytest.raises(PlacementError, match=message):
        run.prepare_camera()
    assert run.rt.click.call_count == clicks
    run.rt.press_key.assert_not_called()
    run.rt.swipe.assert_not_called()
    run.grid.assert_not_called()


def test_stop_while_waiting_for_moon_never_clicks_again():
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock()
    run.vision.button.return_value = (175, 37)
    run.rt.capture.side_effect = ["before", TaskStopped("stop")]
    with pytest.raises(TaskStopped):
        run.reset_heading()
    run.rt.click.assert_called_once()


@pytest.mark.parametrize("overhead", [True, False])
@pytest.mark.parametrize("at_ten", [True, False])
def test_camera_only_adjusts_unfinished_steps_after_reset(overhead, at_ten):
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock()
    run.reset_heading = Mock()
    run.grid = Mock(return_value=Grid((640, 320), (52., 0.), (0., 52.)) if overhead else None)
    run.park = Mock(side_effect=["initial", "zoomed"])
    run.vision.button.side_effect = lambda frame, name: (
        None if name == "ten" and frame == "initial" and not at_ten else (1230, 130)
    )
    run.prepare_camera()
    run.reset_heading.assert_called_once()
    assert run.rt.click.call_count == int(not at_ten)
    contacts = [call.kwargs.get("contact", 0) for call in run.rt.swipe.call_args_list]
    assert contacts == ([1] if not overhead else []) + ([0] if not at_ten else [])


def test_unconfirmed_camera_stops_before_site_search(monkeypatch):
    run = layout_with_inventory(monkeypatch, [[stack(1)]])
    run.prepare_camera.side_effect = PlacementError("未确认已切到 10 层")
    with pytest.raises(PlacementError, match="10 层"):
        run.run(dict(mode="place", rows=1, cols=1, cells=["白百合"]))
    run.find_site.assert_not_called()
    run.place.assert_not_called()
    action.write_json.assert_not_called()


def test_failed_or_stopped_scan_never_writes(monkeypatch):
    save = Mock()
    monkeypatch.setattr(action, "write_json", save)
    run = FlowerPlacement(Mock(stopped=False))
    run.vision = Mock()
    run.pages = Mock(return_value=["page"])
    run.vision.stacks.return_value = []
    with pytest.raises(PlacementError):
        run.scan("page", "test")
    run.rt.stopped = True
    run.vision.stacks.return_value = [stack(9)]
    with pytest.raises(TaskStopped):
        run.scan("page", "test")
    save.assert_not_called()


def test_occupied_or_uncertain_cell_is_never_dragged():
    run = FlowerPlacement(Mock(stopped=False))
    run.park = Mock(return_value=drop_frames()[0])
    run.probe = Mock(side_effect=[((50, 110), "occupied"), ((102, 110), "unknown")])
    run.find_stack = Mock()
    for col in range(2):
        run.place(Target("白百合", col, 0), (50+col*52, 110))
    assert run.skipped == 2
    run.rt.swipe.assert_not_called()
    run.find_stack.assert_not_called()


def drop_frames():
    before = np.full((720, 1280, 3), (100, 110, 20), np.uint8)
    after = before.copy()
    after[133:147, 493:507] = (45, 160, 112)
    return before, after


def test_drop_confirmation_rejects_thin_grid_lines_and_adjacent_flowers():
    before, after = drop_frames()
    after[139:141] = 128
    after[:, 551:553] = 128
    assert drop_visible(before, after, (500, 140))
    assert not drop_visible(before, after, (552, 140))


def test_successful_drop_checks_correct_stack_without_hovering_back_on_flower():
    run = FlowerPlacement(Mock(stopped=False))
    run.park = Mock(side_effect=drop_frames())
    run.check_bar = Mock()
    run.probe = Mock(return_value=((500, 140), "empty"))
    run.find_stack = Mock(return_value=stack(32, name="黄百合"))
    run.vision = Mock()
    run.vision.stacks.return_value = [stack(6, False, "黄百合"), stack(31, name="黄百合")]
    run.place(Target("黄百合", 1, 0), (500, 140))
    run.probe.assert_called_once()
    run.rt.swipe.assert_called_once()
    assert run.placed == 1


def test_temporary_unreadable_count_only_rechecks_screenshot():
    run = FlowerPlacement(Mock(stopped=False))
    before, after = drop_frames()
    run.park = Mock(side_effect=[before, after])
    run.rt.capture.return_value = after
    run.check_bar = Mock()
    run.probe = Mock(return_value=((500, 140), "empty"))
    run.find_stack = Mock(return_value=stack(32))
    run.vision = Mock()
    run.vision.stacks.side_effect = [[stack(None)], [stack(31)]]
    run.place(Target("白百合", 1, 0), (500, 140))
    assert run.placed == 1
    run.probe.assert_called_once()
    run.rt.swipe.assert_called_once()


def test_stop_if_stock_changes_after_the_initial_check():
    run = FlowerPlacement(Mock(stopped=False))
    before, after = drop_frames()
    run.park = Mock(side_effect=[before, after, after])
    run.check_bar = Mock()
    run.probe = Mock(side_effect=[((500, 140), "empty"), ((552, 140), "empty")])
    run.pages = Mock(return_value=["page"])
    run.vision = Mock()
    run.vision.stacks.side_effect = [[stack(1)], [], []]
    run.place(Target("白百合", 0, 0), (500, 140))
    with pytest.raises(PlacementError, match="第 1 行第 2 列.*白百合"):
        run.place(Target("白百合", 1, 0), (552, 140))
    assert run.placed == 1
    assert run.rt.swipe.call_count == 1
    assert run.rt.swipe.call_args.args == (69, 650, 500, 140)


@pytest.mark.parametrize(("visible", "count", "details"), [
    (True, 2, "目标格已变化，花苞库存 2 → 2"),
    (True, None, "目标格已变化，花苞库存 2 → 未读到"),
    (False, 1, "未见目标格变化，花苞库存 2 → 1"),
])
def test_conflict_or_unverified_drop_does_not_retry(visible, count, details):
    run = FlowerPlacement(Mock(stopped=False))
    before, after = drop_frames()
    run.park = Mock(side_effect=[before, after if visible else before])
    run.rt.capture.return_value = after if visible else before
    run.check_bar = Mock()
    run.probe = Mock(return_value=((500, 140), "empty"))
    run.find_stack = Mock(return_value=stack(2))
    run.vision = Mock()
    run.vision.stacks.return_value = [stack(count)]
    with pytest.raises(PlacementError, match=details + "。未重试"):
        run.place(Target("白百合", 2, 1), (500, 140))
    run.rt.swipe.assert_called_once()
    run.probe.assert_called_once()


def search_fixture(occupied=(), uncertain=()):
    run = FlowerPlacement(Mock(stopped=False))
    run.park = Mock()
    run.locate_grid = Mock(return_value=Grid(MAP_CENTER, (52., 0.), (0., 52.)))
    checked = set()

    def probe(base, point, *, searching):
        assert searching and point not in checked
        checked.add(point)
        return point, "occupied" if point in occupied else "unknown" if point in uncertain else "empty"

    run.probe = Mock(side_effect=probe)
    return run, checked


def test_automatic_search_selects_nearest_clear_layout_without_user_hover():
    run, checked = search_fixture()
    site = run.find_site(3, 3, [])
    assert site[4] == MAP_CENTER
    assert len(checked) == 9
    run.rt.swipe.assert_not_called()
    run.rt.click.assert_not_called()
    run.rt.cursor_position.assert_not_called()


def test_automatic_search_checks_seed_spaces_and_reuses_overlapping_probes():
    run, checked = search_fixture(occupied=[MAP_CENTER], uncertain=[(640, 152)])
    site = run.find_site(3, 3, [])
    assert MAP_CENTER not in site and (640, 152) not in site
    assert set(site).issubset(checked)
    assert MAP_CENTER in checked
    run.rt.swipe.assert_not_called()


def test_marked_obstacle_does_not_require_a_clear_square():
    run, checked = search_fixture(occupied=[MAP_CENTER])
    site = run.find_site(3, 3, [False]*4 + [True] + [False]*4)
    assert site[4] == MAP_CENTER
    assert len(checked) == 8 and MAP_CENTER not in checked


def test_no_room_stops_before_inventory_drag():
    run, _ = search_fixture(occupied=[MAP_CENTER])
    with pytest.raises(PlacementError, match="尚未摆放"):
        run.find_site(9, 9, [])
    run.rt.swipe.assert_not_called()
    run.rt.drag_with_preview.assert_not_called()


def test_locate_grid_moves_mouse_automatically_and_stops_if_no_grid():
    rt = Mock(stopped=False)
    run = FlowerPlacement(rt)
    run.check_bar = Mock()
    run.grid = Mock(return_value=None)
    with pytest.raises(PlacementError, match="粗网格"):
        run.locate_grid()
    assert rt.move.call_args_list[0].args == MAP_CENTER
    rt.swipe.assert_not_called()


def test_nine_rows_fit_between_the_construction_controls_at_level_ten():
    grid = Grid((635, 242), (52.4, .3), (-.4, 52.))
    sites = list(candidate_sites(grid, 9, 9))
    assert len(sites) == 1
    assert sites[0][0] == (427, 33)
    assert sites[0][-1] == (843, 451)


POND_GRID = Grid((406, 54), (50.14, .16), (-.41, 49.65))


def preview_frame(center, *, height=50, color=(50, 218, 109)):
    frame = np.full((720, 1280, 3), (48, 151, 71), np.uint8)
    x, y = center
    cv2.rectangle(frame, (x-24, y-height//2+1), (x+24, y+height//2-1), color, 2)
    return frame


@pytest.mark.parametrize("height", [50, 45])
def test_drag_preview_requires_four_green_edges_at_the_expected_tile(height):
    grid = Grid((405, 54), (50., 0.), (0., float(height)))
    point = grid.point(12, 12)
    x, y = point
    frame = preview_frame(point, height=height)
    assert preview_center(frame, (x-6, y-8), grid) == point
    assert not preview_center(frame, (x-25, y), grid)
    assert not preview_center(preview_frame(point, color=(45, 60, 243)), point, grid)
    frame[y-6:y+6, x-5:x+5] = (50, 218, 109)
    frame[y+height//2-4:] = 0
    assert not preview_center(frame, point, grid)
    assert not preview_center(np.full_like(frame, (50, 218, 109)), point, grid)


def preview_fixture():
    rt = Mock(stopped=False)
    run = FlowerPlacement(rt)
    run.vision = Mock(sx=1., sy=1.)
    run.vision.button.return_value = (351, 46)
    run.vision.stacks.return_value = [stack(7)]
    run.vision.flowers_open.return_value = False
    run.park = Mock(return_value=drop_frames()[0])
    run.check_bar = Mock()
    run.locate_grid = Mock(return_value=POND_GRID)
    rt.cursor_position.side_effect = lambda: rt.move.call_args.args
    rt.capture.side_effect = lambda: preview_frame(rt.cursor_position())
    rt.drag_with_preview.side_effect = lambda start, check, *, cancel_key: check()
    return run


@pytest.mark.parametrize(("rows", "cols", "start", "end"), [
    (10, 9, POND_GRID.center, (803, 502)),
    (13, 13, (256, 54), (852, 651)),  # Shift left of the persistent load indicator.
])
def test_pond_search_includes_tiles_under_inventory_and_cancels_before_placing(rows, cols, start, end):
    run = preview_fixture()
    run.preview_tile = Mock(wraps=run.preview_tile)
    site = run.find_site(rows, cols, [])
    run.locate_grid.assert_called_once_with((405, 54))
    assert site[0] == start and site[-1] == end
    assert len(set(site)) == run.preview_tile.call_count == rows*cols
    assert run.rt.drag_with_preview.call_count == 1
    assert run.rt.drag_with_preview.call_args.kwargs == {"cancel_key": "stow_tool"}
    assert run.vision.stacks.call_count == 2
    assert run.placed == 0
    run.rt.swipe.assert_not_called()


def test_preview_search_skips_conflict_and_reuses_checks_without_pond():
    run = preview_fixture()
    run.vision.button.return_value = None
    conflict = next(candidate_sites(POND_GRID, 10, 9, preview=True))[0]
    run.preview_tile = Mock(side_effect=lambda p: None if p == conflict else p)
    site = run.find_site(10, 9, [])
    run.locate_grid.assert_called_once_with(None)
    assert conflict not in site
    assert [call.args[0] for call in run.preview_tile.call_args_list].count(conflict) == 1


def test_dim_hover_switches_to_preview_without_reusing_an_occupied_tile():
    run = preview_fixture()
    grid = Grid((660, 236), (50.42, -.37), (.45, 50.19))
    run.locate_grid.return_value = grid
    occupied = grid.point(4, 0)
    dim = grid.point(-4, 4)

    def hover(_base, point, *, searching):
        return point, "occupied" if point == occupied else "unknown" if point == dim else "empty"

    # Exclude an occupied square even if the preview would report it as green.
    run.probe = Mock(side_effect=hover)
    run.preview_tile = Mock(side_effect=lambda p: p)
    site = run.find_site(9, 9, [])
    assert len(site) == 81 and dim in site
    run.rt.drag_with_preview.assert_called_once()
    checked = {call.args[1] for call in run.probe.call_args_list}
    assert {dim, occupied} <= checked
    assert occupied not in site


def test_missing_space_or_failed_recall_never_starts_placement():
    run = preview_fixture()
    run.preview_tile = Mock(return_value=None)
    with pytest.raises(PlacementError, match="尚未摆放"):
        run.find_site(10, 10, [])
    run.rt.drag_with_preview.assert_called_once()
    run.rt.swipe.assert_not_called()
    run = preview_fixture()
    with pytest.raises(PlacementError, match="尚未摆放"):
        run.find_site(16, 13, [])
    run.rt.drag_with_preview.assert_not_called()
    run.vision.stacks.side_effect = [[stack(7)], [stack(6)]]
    run.preview_tile = Mock(side_effect=lambda p: p)
    with pytest.raises(PlacementError, match="收回"):
        run.find_site(13, 13, [])
    assert run.placed == 0


@pytest.mark.parametrize(("green", "count", "ok"), [(True, 6, True), (True, 7, False), (False, 6, False)])
def test_covered_tile_needs_both_live_preview_and_count_decrease(green, count, ok):
    run = preview_fixture()
    run.preview_grid = POND_GRID
    run.find_stack = Mock(return_value=stack(7))
    run.vision.stacks.return_value = [stack(count)]
    pos = POND_GRID.point(12, 12)
    if not green:
        run.rt.capture.side_effect = lambda: preview_frame(pos, color=(40, 55, 235))
    target = Target("白百合", 12, 12)
    if ok:
        run.place(target, pos)
        assert run.placed == 1
    else:
        with pytest.raises(PlacementError, match="未重试|已取消"):
            run.place(target, pos)
        assert run.placed == 0
    run.rt.drag_with_preview.assert_called_once()


@pytest.mark.parametrize("result", ["drop", "recall", "stop"])
def test_drag_recall_precedes_mouse_release_even_on_stop(result):
    rt = Mock(stopped=False)
    rt.game_keys.get.return_value.code = 82
    rt.cursor_position.return_value = (630, 650)
    events = []
    adapter = rt._foreground_input.return_value
    adapter.mouse_down.side_effect = lambda _: events.append("down")
    adapter.release_mouse.side_effect = lambda _: events.append("up")
    rt.controller.post_click_key.side_effect = lambda key: events.append(key) or Mock()

    def inspect():
        events.append("preview")
        if result == "stop":
            rt.stopped = True
            raise TaskStopped("stop")
        return result == "drop"

    if result == "stop":
        with pytest.raises(TaskStopped):
            Runtime.drag_with_preview(rt, (630, 650), inspect, cancel_key="stow_tool")
    else:
        assert Runtime.drag_with_preview(rt, (630, 650), inspect, cancel_key="stow_tool") == (result == "drop")
    assert events == (["down", "preview", "up"] if result == "drop" else ["down", "preview", 82, "up"])


@pytest.mark.parametrize("pointer", [None, (620, 650)])
def test_drag_never_presses_if_the_game_did_not_receive_the_initial_move(pointer):
    rt = Mock(stopped=False)
    rt.cursor_position.return_value = pointer
    with pytest.raises(RuntimeError, match="起点"):
        Runtime.drag_with_preview(rt, (630, 650), Mock(), cancel_key="stow_tool")
    rt._foreground_input.return_value.mouse_down.assert_not_called()


@pytest.mark.parametrize("center", [(408, 38), (53, 341), (1232, 315), (408, 683)])
def test_inward_pointer_keeps_the_original_preview_center(center):
    run = preview_fixture()
    run.preview_grid = POND_GRID
    run.rt.capture.side_effect = lambda: preview_frame(center)
    assert run.preview_tile(center) == center
    cursor = drag_point(center)
    assert cursor != center
    run.rt.move.assert_called_once_with(*cursor)
    assert 60 <= cursor[0] <= 1220 and 50 <= cursor[1] <= 670


def test_too_little_room_to_move_inward_never_probes_an_adjacent_square():
    run = preview_fixture()
    run.preview_grid = POND_GRID
    assert run.preview_tile((640, 25)) is None
    run.rt.move.assert_not_called()
    run.rt.capture.assert_not_called()


def test_small_layout_drag_stays_inside_both_card_and_target():
    run = FlowerPlacement(Mock(stopped=False))
    before, after = drop_frames()
    after[31:45, 400:414] = (45, 160, 112)
    run.park = Mock(side_effect=[before, after])
    run.check_bar = Mock()
    run.probe = Mock(return_value=((407, 38), "empty"))
    run.find_stack = Mock(return_value=Stack("白百合", True, 7, (1240, 650)))
    run.vision = Mock()
    run.vision.stacks.return_value = [stack(6)]
    run.place(Target("白百合", 0, 0), (407, 38))
    assert run.rt.swipe.call_args.args == (1220, 650, 407, 50)
    assert run.placed == 1


@pytest.mark.parametrize("color", [(16, 150, 82), (41, 221, 190), (31, 192, 110)])
def test_green_preview_on_shaded_and_yellow_ground(color):
    point = (509, 645)
    frame = preview_frame(point, color=color)
    cv2.rectangle(frame, (487, 623), (531, 667), color, -1)
    assert preview_center(frame, (505, 636), POND_GRID) == point


def test_full_cell_pan_cancels_despite_matching_green_box():
    run = preview_fixture()
    run.preview_grid = POND_GRID
    point = (560, 337)
    ground = np.random.default_rng(42).integers(40, 120, (720, 1280, 3), dtype=np.uint8)
    run.map_frame = ground
    shifted = np.roll(ground, 50, axis=1)
    cv2.rectangle(shifted, (536, 313), (584, 361), (50, 218, 109), 2)
    assert preview_center(shifted, point, POND_GRID) == point
    assert camera_moved(ground, shifted)
    run.rt.capture.side_effect = lambda: shifted
    with pytest.raises(PlacementError, match="镜头移动"):
        run.preview_tile(point)
    stationary = ground.copy()
    stationary[270:400, 500:630] = shifted[270:400, 500:630]
    stationary[500:] = 0
    assert not camera_moved(ground, stationary)
