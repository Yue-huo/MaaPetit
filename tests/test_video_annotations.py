"""The video channel must use the same results and coordinate system as the action."""

import mmap
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from maapetit.agent import inland_fishing_vision, shop_layout_vision, task_video, video_annotations as annotations
from maapetit.agent.action import claim_tasks, inland_lake_fishing as pond
from maapetit.agent.coastal_ai import FishDetection
from maapetit.agent.daily import runtime
from maapetit.agent.navigation.line_contour import LineContour2DPlan
from maapetit.agent.recognition import ui_template


@pytest.fixture
def channel(monkeypatch):
    with mmap.mmap(-1, 2048) as shared:
        monkeypatch.setattr(annotations, "_channel", lambda: shared)
        assert annotations.snapshot() == {}
        yield shared


@pytest.fixture
def frame():
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def test_ocr_uses_restored_screen_coordinates_and_only_shares_boxes(channel, frame):
    detail = SimpleNamespace(
        filtered_results=[], all_results=[], best_result=None,
        raw_detail={"filtered": [{"text": "private-name", "box": [400, 100, 80, 40]}]},
    )
    action = runtime.Runtime.__new__(runtime.Runtime)
    action.context = Mock()
    action.context.run_recognition.return_value = detail
    action.frame_viewport = SimpleNamespace(horizontal_scale=0.75)
    hits = action.ocr(frame=frame, anchor="world")
    assert hits[0].text == "private-name"
    assert hits[0].box == (300, 100, 60, 40)
    assert annotations.snapshot() == {"boxes": [hits[0].box]}
    assert b"private-name" not in channel[:]
    action.context.run_recognition.assert_called_once()


def test_only_normalized_frames_contribute_custom_matches(channel, frame, monkeypatch):
    icon = np.random.default_rng(14).integers(0, 2, (25, 65), dtype=np.uint8) * 255
    frame[20:45, 12:77] = icon[:, :, None]
    monkeypatch.setattr(ui_template, "prepared_template", lambda *a, **kw: SimpleNamespace(image=icon))
    detector = ui_template.UITemplateRecognition()
    argv = SimpleNamespace(image=frame[:200], custom_recognition_param={"template": "button.png"})
    box = (12, 20, 65, 25)
    assert tuple(detector.analyze(None, argv).box) == box
    assert annotations.snapshot() == {}
    argv.image = frame
    assert tuple(detector.analyze(None, argv).box) == box
    assert annotations.snapshot() == {"boxes": [box]}
    frame.fill(0)
    assert detector.analyze(None, argv).box is None
    assert annotations.snapshot() == {"boxes": [box]}


def test_shop_grid_draws_all_accepted_coins(channel, frame):
    icon = np.random.default_rng(7).integers(0, 256, (17, 19, 3), dtype=np.uint8)
    for x in (100, 705, 861):
        frame[307:324, x:x + 19] = icon
    centers = shop_layout_vision.detect_coin_centers(frame, template=icon, threshold=0.99)
    assert len(centers) == 2
    assert sorted(annotations.snapshot()["boxes"]) == [(705, 307, 19, 17), (861, 307, 19, 17)]


def test_single_probe_keeps_existing_result_on_miss_and_bounds_batch_size(channel):
    hit = SimpleNamespace(box=(30, 70, 12, 10))
    detect = annotations.show_box(lambda result: result)
    assert detect(hit) is hit
    assert detect(None) is None
    assert annotations.snapshot() == {"boxes": [hit.box]}
    results = [SimpleNamespace(box=(i, 70, 12, 10)) for i in range(50)]
    assert annotations.show_boxes(lambda: results)() is results
    assert annotations.snapshot()["boxes"] == [hit.box for hit in results[:24]]


def test_claim_match_includes_roi_offset_without_click(channel, frame):
    icon = np.random.default_rng(13).integers(0, 256, (30, 20, 3), dtype=np.uint8)
    frame[150:180, 280:300] = icon
    assert claim_tasks._match_template_center(frame, icon, (200, 100, 200, 150)) == (290, 165)
    assert annotations.snapshot() == {"boxes": [(280, 150, 20, 30)]}


def test_pond_scan_and_route_reach_renderer_with_hud_off(channel, frame, monkeypatch):
    detector = Mock()
    fish = FishDetection(310, 215, (290, 200, 40, 30), 1200, 0.95, False, 300)
    detector.detect.side_effect = [[fish], []]
    monkeypatch.setattr(inland_fishing_vision, "get_fish_detector", lambda: detector)
    monkeypatch.setattr(pond.debug_hud, "is_active", lambda: False)
    plan = LineContour2DPlan(found=True, at_dead_end=False, target_xy=(640, 300), preview_xy=(600, 220))
    pond._update_inland_patrol_hud(plan, Mock(), Mock())
    hits = inland_fishing_vision.detect_inland_fish_shadows(frame, use_inland_seg=False)
    assert len(hits) == detector.detect.call_count == 1
    marks = annotations.snapshot()
    assert marks["boxes"] == [hits[0].box] == [fish.box]
    assert marks["path"] == [pond.PLAYER_TILE_CENTER_XY, plan.target_xy, plan.preview_xy]
    rendered = task_video.render(frame, 1, 0, marks)
    assert tuple(rendered[200, 290]) == (0, 165, 255)
    assert tuple(rendered[350, 640]) == (255, 230, 10)
    assert inland_fishing_vision.detect_inland_fish_shadows(frame, use_inland_seg=False) == []
    assert annotations.snapshot() == {"path": marks["path"]}
    pond._update_inland_patrol_hud(LineContour2DPlan(False, False), Mock(), Mock())
    assert annotations.snapshot() == {}


def test_no_subscriber_does_not_read_detections(monkeypatch):
    monkeypatch.setattr(annotations, "_channel", lambda: None)

    class Unread:
        @property
        def box(self):
            raise AssertionError("inactive preview inspected a result")

    hits = [Unread()]
    assert annotations.show_boxes(lambda: hits)() is hits


@pytest.mark.parametrize("preview", [(0, 0), (640, 240)])
def test_route_skips_unset_or_duplicate_preview_points(channel, preview):
    annotations.publish_route((640, 450), (640, 240), preview)
    assert annotations.snapshot() == {"path": [(640, 450), (640, 240)]}
