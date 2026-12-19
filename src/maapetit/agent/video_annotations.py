"""Short-lived geometry from the agent to the local task video worker.

Coordinates are in MaaPetit's normalized 1280x720 space. The ``keys`` layer holds
``(kind, code)`` rows for the keys (kind 0) and mouse buttons (kind 1) held at the
last capture. No frames, recognition text, instance IDs or task arguments are shared
by the annotation channel.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import lru_cache, wraps
from itertools import islice
import mmap
import os
import struct
import sys
import time
from typing import TYPE_CHECKING, Protocol
import zlib

if TYPE_CHECKING:
    from maapetit.agent.img_types import Frame

# Each layer has an independent timestamp. A stale click must not get a new
# lifetime just because a later recognition refreshed the boxes.
_LAYERS = {"boxes": (8, 4), "path": (520, 2), "click": (1032, 2), "keys": (1544, 2)}
_HEADER = struct.Struct("<dII")
_PULSE = struct.Struct("<d")
_LIMIT = 24


class _Boxed(Protocol):
    @property
    def box(self) -> tuple[int, int, int, int]: ...


def publish_frame_boxes(frame: Frame | None, boxes: Iterable[Iterable[float]]) -> None:
    """Crops, panoramas and enlarged OCR inputs use a different coordinate space."""
    if getattr(frame, "shape", ())[:2] == (720, 1280):
        publish("boxes", boxes)


def show_boxes[**P, T: _Boxed](detect: Callable[P, list[T]]) -> Callable[P, list[T]]:
    """Forward screen-space detections without rerunning the detector or copying frames."""
    @wraps(detect)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> list[T]:
        hits = detect(*args, **kwargs)
        # A new scan supersedes the previous one, even when it found nothing.
        publish("boxes", (hit.box for hit in hits))
        return hits

    return wrapped


def show_box[**P, T: _Boxed](detect: Callable[P, T | None]) -> Callable[P, T | None]:
    """A missed UI probe must not erase the successful probe next to it."""
    @wraps(detect)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T | None:
        result = detect(*args, **kwargs)
        if result is not None:
            publish("boxes", (result.box,))
        return result

    return wrapped


def publish_route(
    start: tuple[float, float], target: tuple[float, float], preview: tuple[float, float], *, found: bool = True,
) -> None:
    """Omit the planner's unset (0, 0) points and clear the old route when guidance is lost."""
    if not found or target == (0, 0):
        publish("path", ())
        return
    publish("path", (start, target) if preview in ((0, 0), target) else (start, target, preview))


def select_channel(tag: str | None) -> None:
    """Rebind the preview process when its window is reused by another run."""
    _channel.cache_clear()
    if tag:
        os.environ["MAAPETIT_VIDEO_CHANNEL"] = tag
    else:
        os.environ.pop("MAAPETIT_VIDEO_CHANNEL", None)


@lru_cache(maxsize=1)
def _channel() -> mmap.mmap | None:
    tag = os.getenv("MAAPETIT_VIDEO_CHANNEL")
    if tag and sys.platform == "win32":
        try:
            return mmap.mmap(-1, 2048, tagname="Local\\" + tag)
        except OSError:
            pass
    return None


def publish(layer: str, points: Iterable[Iterable[float]]) -> None:
    """Best effort only. Skip the conversion entirely when no viewer is listening."""
    channel = _channel()
    if channel is None:
        return
    now = time.monotonic()
    if not 0 <= now - _PULSE.unpack_from(channel)[0] < 1:
        return
    offset, fields = _LAYERS[layer]
    row = struct.Struct("<" + "i" * fields)
    try:
        payload = b"".join(row.pack(*map(round, p)) for p in islice(points, _LIMIT))
    except (OverflowError, TypeError, ValueError, struct.error):
        return
    block = _HEADER.pack(now, len(payload), zlib.crc32(payload)) + payload
    channel[offset:offset + len(block)] = block


def snapshot() -> dict[str, list[tuple[int, ...]]]:
    channel = _channel()
    marks = {}
    if channel is None:
        return marks
    now = time.monotonic()
    _PULSE.pack_into(channel, 0, now)
    for name, (offset, fields) in _LAYERS.items():
        block = channel[offset:offset + 512]
        stamp, size, check = _HEADER.unpack_from(block)
        row = struct.Struct("<" + "i" * fields)
        if not 0 <= now - stamp < 0.55 or not 0 < size <= _LIMIT * row.size or size % row.size:
            continue
        payload = block[_HEADER.size:_HEADER.size + size]
        if zlib.crc32(payload) == check:
            marks[name] = [tuple(map(int, item)) for item in row.iter_unpack(payload)]
    return marks
