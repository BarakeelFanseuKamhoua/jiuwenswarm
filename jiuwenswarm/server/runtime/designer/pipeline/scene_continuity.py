# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Schedule a visual handoff between shots belonging to one scene."""

from __future__ import annotations

import asyncio
import base64
import io
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jiuwenswarm.common.schema.designer_graph import DesignerExecutionGraph, DesignerGraphNode
    from jiuwenswarm.server.runtime.designer.handlers.types import NodeExecutionContext

from jiuwenswarm.common.schema.designer_graph import node_clip_index, node_pipeline


def scene_predecessors(graph: DesignerExecutionGraph) -> dict[str, str]:
    """Use authored scene identity, then unambiguous scene-card wiring."""
    nodes = graph.get("nodes") or []
    scenes = {n["id"] for n in nodes if node_pipeline(n) == "scene"}
    wired = {}
    for edge in graph.get("edges") or []:
        if edge.get("source") in scenes:
            wired.setdefault(edge["target"], set()).add(edge["source"])
    previous = {}
    parents = {}
    clips = sorted(
        (n for n in nodes if n.get("type") == "video" and node_pipeline(n) == "clip"),
        key=node_clip_index,
    )
    for clip in clips:
        cfg = clip.get("config") or {}
        nid = clip["id"]
        candidates = wired.get(nid) or scenes
        plate = cfg.get("scene_node_id") or (cfg.get("identity_refs") or {}).get("scene_node_id")
        if not plate and len(candidates) == 1:
            plate = next(iter(candidates))
        scene = cfg.get("scene_id") or cfg.get("setting_id") or plate
        if scene:
            if scene in previous:
                parents[nid] = previous[scene]
            previous[scene] = nid
    return parents


def scheduled_graph(graph: DesignerExecutionGraph) -> DesignerExecutionGraph:
    """Add ordering edges to the compiler view only. Media bindings stay explicit."""
    edges = list(graph.get("edges") or [])
    pairs = {(edge.get("source"), edge.get("target")) for edge in edges}
    for target, source in scene_predecessors(graph).items():
        if (source, target) not in pairs:
            edges.append({"source": source, "target": target, "continuity_order": True})
    if len(edges) == len(graph.get("edges") or []):
        return graph
    order = TopologicalSorter()
    for edge in edges:
        order.add(edge["target"], edge["source"])
    try:
        order.prepare()
    except CycleError as exc:
        raise ValueError(f"Scene continuity conflicts with canvas ordering: {exc.args[1]}") from exc
    return {**graph, "edges": edges}


def frame_sheet(video: Path) -> bytes:
    """Decode in presentation order and keep samples across the clip plus its final frame."""
    import imageio_ffmpeg
    from PIL import Image

    width, height = 448, 336
    size = (width, height)
    reader = imageio_ffmpeg.read_frames(str(video), output_params=[
        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
    ])
    samples = []
    try:
        meta = next(reader)
        stride = max(1, round(meta["duration"] * meta["fps"] / 11))
        last = None
        for index, frame in enumerate(reader):
            if index % stride == 0 and len(samples) < 11:
                samples.append((index, frame))
            last = (index, frame)
        if last is None:
            raise ValueError("The previous clip contains no decodable frames")
        if samples[-1][0] != last[0]:
            samples.append(last)
    finally:
        reader.close()
    columns = min(3, len(samples))
    sheet = Image.new("RGB", (columns * width, ((len(samples) + columns - 1) // columns) * height))
    for pos, (_, frame) in enumerate(samples):
        sheet.paste(Image.frombytes("RGB", size, frame), (pos % columns * width, pos // columns * height))
    out = io.BytesIO()
    sheet.save(out, "JPEG", quality=88)
    return out.getvalue()


async def scene_staging(ctx: NodeExecutionContext, node: DesignerGraphNode, prompt: str) -> str:
    parent = scene_predecessors(ctx.graph).get(node["id"])
    if not parent:
        return ""
    from openai import AsyncOpenAI
    from jiuwenswarm.server.jiuwenmate.media.vision_runtime import resolve_vision_config
    from jiuwenswarm.server.runtime.designer.handlers.common import node_output_video_paths

    paths = node_output_video_paths(ctx, parent)
    if not paths:
        raise ValueError(f"Render {parent} before continuing its scene in {node['id']}")
    config = resolve_vision_config()
    jpeg = await asyncio.to_thread(frame_sheet, paths[0])
    uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    system = (
        "You are the next shot's continuity supervisor. The grid samples the preceding "
        "clip of this scene in reading order. The last filled cell is its ending. "
        "Write up to three sentences staging the opening of the supplied next shot. "
        "Track each visible person's last position relative to fixed landmarks and other people, "
        "facing, clothes, held props, entries, exits and partial occlusion. Translate those "
        "world positions into the requested new camera angle. Distinguish leaving the room "
        "from leaving the frame. Honor planned movement, cast, camera and character cards. "
        "Omit uncertain details, dialogue, grid terminology and repeated action. "
        "Use the next shot's language. Return only the staging prose."
    )
    if config is None:
        from jiuwenswarm.server.runtime.designer.model_tools import (
            call_model_tool, model_text_or_raise, preferred_designer_model_ref,
        )
        result = await call_model_tool(
            system=system, prompt=prompt, images=[uri],
            preferred_model=preferred_designer_model_ref(ctx.graph),
        )
        return model_text_or_raise(result)
    async with AsyncOpenAI(api_key=config.api_key, base_url=config.base_url, max_retries=0,
                           timeout=120) as client:
        completion = await client.chat.completions.create(
            model=config.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": uri}},
                ]},
            ],
        )
    staging = (completion.choices[0].message.content or "").strip()
    if not staging:
        raise ValueError(f"Vision returned no staging for the transition from {parent}")
    return staging
