"""Bounded, data-only interface to the native renderer and FFmpeg."""

import hashlib
import math
import subprocess
from pathlib import Path

FPS = 24


def dimensions(ratio: str) -> tuple[int, int]:
    a, b = map(int, ratio.split(":"))
    if min(a, b) < 1 or max(a, b) > 100 or max(a, b) > 2.5 * min(a, b):
        raise ValueError("unsupported guide aspect ratio")
    unit = round(math.sqrt(520000 / (a * b)) / 2) * 2
    return a * unit, b * unit


def _track(keys: list, *, camera: bool = False) -> list[str]:
    if not isinstance(keys, list) or not 2 <= len(keys) <= 32:
        raise ValueError("expected 2 to 32 keyframes")
    lines = [str(len(keys))]
    last = -1
    for key in keys:
        if not isinstance(key, list) or len(key) != 7 or any(
            type(v) not in (float, int) or not math.isfinite(v) or abs(v) > 720 for v in key
        ):
            raise ValueError("invalid numeric keyframe")
        t, x, y, z, a, b, c = key
        if not last < t <= 1 or (last < 0 and t != 0):
            raise ValueError("timestamps must increase from zero")
        if camera and (y <= 0 or math.hypot(a - x, c - z) < 0.05):
            raise ValueError("degenerate camera")
        last = t
        lines.append(" ".join(map(str, key)))
    if last != 1:
        raise ValueError("track must cover the shot")
    return lines


def encode_shot(shot: dict, size: tuple[int, int], seconds: int) -> bytes:
    objects = shot["objects"]
    if not isinstance(objects, list) or len(objects) > 32:
        raise ValueError("too many objects")
    lines = [f"{size[0]} {size[1]} {seconds * FPS} {len(objects)}", *_track(shot["camera"], camera=True)]
    seen = set()
    for obj in objects:
        name, kind, scale = obj["id"], obj["kind"], obj["size"]
        if not isinstance(name, str) or not name.strip() or name in seen or kind not in ("actor", "prop"):
            raise ValueError("invalid object identity or kind")
        if type(scale) not in (int, float) or not .02 <= scale <= 3:
            raise ValueError("invalid size")
        seen.add(name)
        code = int.from_bytes(hashlib.sha256(name.encode()).digest()[:3], "big")
        lines.extend([f"{code if kind == 'actor' else ~code} {scale}", *_track(obj["keys"])])
    return ("\n".join(lines) + "\n").encode("ascii")


def render(directory: Path, executable: Path, ffmpeg: str, plan: dict, durations: list[int], ratio: str) -> None:
    """Split on shot boundaries before encoding, concatenate without re-encoding."""
    shots = plan["shots"]
    if not isinstance(shots, list) or len(shots) != len(durations):
        raise ValueError("shot count mismatch")
    width, height = dimensions(ratio)
    streams = []
    for index, (shot, seconds) in enumerate(zip(shots, durations), 1):
        if type(shot["index"]) is not int or shot["index"] != index:
            raise ValueError("missing or reordered shot")
        streams.append(encode_shot(shot, (width, height), seconds))

    cmd = [ffmpeg, "-nostdin", "-v", "error", "-n"]
    files = []
    for index, stream in enumerate(streams, 1):
        name = f"shot-{index}.mp4"
        with subprocess.Popen([str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as renderer:
            try:
                renderer.stdin.write(stream)
                renderer.stdin.close()
                subprocess.run(
                    [*cmd, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                     "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
                     "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", name],
                    stdin=renderer.stdout, cwd=directory, timeout=120, check=True,
                )
                if renderer.wait(timeout=5):
                    raise RuntimeError("renderer rejected shot")
            finally:
                if renderer.poll() is None:
                    renderer.kill()
        files.append(f"file '{name}'\n")
    (directory / "shots.txt").write_text("".join(files), encoding="ascii")
    subprocess.run([*cmd, "-f", "concat", "-safe", "1", "-i", "shots.txt", "-c", "copy",
                    "-movflags", "+faststart", "storyboard.mp4"], cwd=directory, timeout=30, check=True)
