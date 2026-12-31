"""Short pitch animations: what happened, then what could have been done.

**Only the ball and the player carrying it move.** The data holds player
positions at one instant, so moving anyone else would be invented. The page says
so next to every video.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mplsoccer import Pitch
from PIL import Image

from beyond_the_result.viz import palette

FPS = 15
_HOLD_START, _MOVE, _HOLD_END = 12, 24, 24  # frames
RED, GREEN = palette.STATUS["critical"], palette.STATUS["good"]
BLUE = palette.CATEGORICAL[0]

Point = tuple[float, float]


class ReplayError(RuntimeError):
    """The video could not be made."""


@dataclass(frozen=True)
class Scene:
    """One movement of the ball."""

    title: str
    path: tuple[Point, ...]
    colour: str
    #: Shown where the ball ends up.
    ending: str
    #: The player moves with the ball, as in a carry.
    carried: bool = False
    #: Names for team-mates, opponents and the player on the ball.
    names: tuple[str, str, str] = ("Team-mate", "Opponent", "Player on the ball")
    direction: str = "Attacking this way →"


def _along(path: tuple[Point, ...], share: float) -> Point:
    """The point ``share`` of the way along a path, at constant speed."""
    points = np.asarray(path, dtype=float)
    steps = np.hypot(*np.diff(points, axis=0).T)
    travelled = np.concatenate([[0.0], np.cumsum(steps)])
    at = share * travelled[-1]
    return float(np.interp(at, travelled, points[:, 0])), float(
        np.interp(at, travelled, points[:, 1])
    )


def _scene_frames(scene: Scene, players: list[dict[str, Any]]) -> list[np.ndarray]:
    figure = Figure(figsize=(9, 6.6), dpi=100, facecolor=palette.SURFACE)
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_axes((0.01, 0.07, 0.98, 0.84))
    Pitch(
        pitch_type="statsbomb", pitch_color=palette.SURFACE, line_color=palette.AXIS, linewidth=1.2
    ).draw(ax=ax)
    figure.text(0.5, 0.945, scene.title, ha="center", va="center", fontsize=17,
                fontweight="bold", color=scene.colour)
    for mate, colour, marker, name in (
        (True, BLUE, "o", scene.names[0]), (False, palette.TEXT_MUTED, "s", scene.names[1]),
    ):
        spots = [p["location"] for p in players if p["teammate"] is mate and not p["actor"]]
        if spots:
            ax.scatter([s[0] for s in spots], [s[1] for s in spots], s=110, c=colour, marker=marker,
                       edgecolors=palette.SURFACE, linewidths=1.5, zorder=3, label=name)
    start = scene.path[0]
    person = ax.scatter(*start, s=210, c=scene.colour, edgecolors=palette.TEXT_PRIMARY,
                        linewidths=1.5, zorder=5, label=scene.names[2])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=12)
    figure.text(0.5, 0.897, scene.direction, ha="center", va="center", fontsize=11,
                color=palette.TEXT_SECONDARY)
    (trail,) = ax.plot([], [], color=scene.colour, lw=3.5, zorder=4)
    ball = ax.scatter(*start, s=60, c="white", edgecolors=palette.TEXT_PRIMARY, linewidths=1.8,
                      zorder=7)
    end = scene.path[-1]
    label = ax.text(
        min(max(end[0], 14), 106), end[1] - 5 if end[1] > 12 else end[1] + 5, scene.ending,
        ha="center", va="center", fontsize=13, fontweight="bold", color=scene.colour, zorder=8,
        bbox={"boxstyle": "round,pad=0.3", "fc": palette.SURFACE, "ec": scene.colour},
    )
    moving = (trail, person, ball, label)
    for artist in moving:
        artist.set_visible(False)
    # The pitch never changes, so it is drawn once and only the ball is redrawn.
    canvas.draw()
    still = canvas.copy_from_bbox(figure.bbox)
    for artist in moving[:3]:
        artist.set_visible(True)

    def picture(share: float) -> np.ndarray:
        canvas.restore_region(still)
        here = _along(scene.path, share)
        drawn = [_along(scene.path, s) for s in np.linspace(0, share, 40)]
        trail.set_data(*zip(*drawn, strict=True))
        ball.set_offsets([here])
        person.set_offsets([here if scene.carried else start])
        label.set_visible(share >= 1)
        for artist in moving:
            if artist.get_visible():
                ax.draw_artist(artist)
        return np.asarray(canvas.buffer_rgba())[..., :3].copy()

    first, last = picture(0.0), picture(1.0)
    middle = [picture(i / _MOVE) for i in range(1, _MOVE)]
    return [first] * _HOLD_START + middle + [last] * _HOLD_END


def render(scenes: list[Scene], players: list[dict[str, Any]]) -> tuple[bytes, str]:
    """The scenes one after another, as ``(data, mime type)``.

    MP4 when ffmpeg is installed, otherwise an animated GIF.
    """
    if not scenes:
        raise ReplayError("there is nothing to show")
    frames = [frame for scene in scenes for frame in _scene_frames(scene, players)]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        images = [Image.fromarray(f) for f in frames]
        out = io.BytesIO()
        images[0].save(out, "GIF", save_all=True, append_images=images[1:],
                       duration=1000 // FPS, loop=0)
        return out.getvalue(), "image/gif"
    height, width, _ = frames[0].shape
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "replay.mp4"
        done = subprocess.run(
            [ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
             "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
            input=b"".join(f.tobytes() for f in frames), capture_output=True, check=False,
        )
        if done.returncode:
            raise ReplayError(done.stderr.decode(errors="replace").strip()[-300:])
        return target.read_bytes(), "video/mp4"
