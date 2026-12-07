# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Schedule a visual handoff between shots belonging to one scene."""

from __future__ import annotations

import asyncio
import base64
import io
import re
from dataclasses import replace
from tempfile import NamedTemporaryFile
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jiuwenswarm.server.runtime.designer.pipeline.reference_binding import ReferenceSlot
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


async def scene_staging(
    ctx: NodeExecutionContext, node: DesignerGraphNode, prompt: str, scene_image: Path | None = None,
    *, select_view: bool = False,
) -> str:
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
    images = [uri]
    if scene_image is not None:
        images.append(str(scene_image))
    system = (
        "You direct the next shot of a film. Image one samples the actual prior clip in reading order; "
        "the last occupied cell is its ending. If present, image two is the same location's scene card. "
        "Use fixed landmarks in both images to locate the camera, entrances, objects, actors and crowd. "
        "Rewrite the supplied shot as ONE self-contained video prompt in its original language. Begin "
        "with the exact new camera position, viewing direction and visible landmarks. For a reverse, "
        "describe what lies behind the old camera; a tighter crop of the former view is insufficient. "
        "With a location sheet, use the matching facing view and render a single continuous full frame. "
        "Keep each visible actor and prop anchored in the world as screen directions change. Distinguish "
        "an exit from a crop or occlusion; retain any background people visible from the new angle. "
        "Keep partial bodies hidden behind the specified landmark. Preserve object color, condition, "
        "quantity and who holds each item, until the requested action actually changes it. "
        "Preserve age, clothes, style, audio and exact dialogue of the authored next shot. Do not add "
        "speakers or repeat earlier actions. Include the intended action and ending as well as the "
        "opening. Return only concise, filmable prose. Use uncertain details only if the brief supplies them."
    )
    from jiuwenswarm.server.runtime.designer.pipeline.video_prompt_practice import resolve_user_origin_prompt

    if resolve_user_origin_prompt(node.get("config") or {}):
        system += (
            " The shot text is a user edit and will be sent verbatim. For this edit return just "
            "one complementary sentence on opening blocking, in the same language."
        )
    if select_view:
        system += (
            " Start your response with one separate line VIEW=TL, VIEW=TR, VIEW=BL, or VIEW=BR. "
            "Choose the quadrant of image two looking TOWARD what the new camera sees. "
            "For a reverse, exclude landmarks behind the new camera even if the draft mentions them. "
            "The video model will receive only the selected location view. State precisely which "
            "body parts and objects appear, and what foreground object conceals the rest. "
            "If the card is a single view or lacks a usable grid, start with VIEW=FULL."
        )
    if config is None:
        from jiuwenswarm.server.runtime.designer.model_tools import (
            call_model_tool, model_text_or_raise, preferred_designer_model_ref,
        )
        result = await call_model_tool(
            system=system, prompt=prompt, images=images,
            preferred_model=preferred_designer_model_ref(ctx.graph),
        )
        return model_text_or_raise(result)
    from jiuwenswarm.server.runtime.designer.model_tools import vision_user_content

    async with AsyncOpenAI(api_key=config.api_key, base_url=config.base_url, max_retries=0,
                           timeout=120) as client:
        completion = await client.chat.completions.create(
            model=config.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": vision_user_content(prompt, images)},
            ],
        )
    staging = (completion.choices[0].message.content or "").strip()
    if not staging:
        raise ValueError(f"Vision returned no staging for the transition from {parent}")
    return staging


def _crop_scene_view(source: Path, view: str, output_dir: Path) -> Path:
    from PIL import Image

    with Image.open(source) as sheet:
        width, height = sheet.size
        x = width // 2 if view.endswith("R") else 0
        y = height // 2 if view.startswith("B") else 0
        right = width if x else width // 2
        bottom = height if y else height // 2
        panel = sheet.crop((x, y, right, bottom)).convert("RGB")
        with NamedTemporaryFile(dir=output_dir, prefix=f"scene_view_{view}_", suffix=".jpg",
                                delete=False) as output:
            panel.save(output, "JPEG", quality=95)
            return Path(output.name)


async def stage_clip_references(
    ctx: NodeExecutionContext, node: DesignerGraphNode, prompt: str, slots: list[ReferenceSlot],
    overrides: dict,
) -> tuple[str, list[ReferenceSlot]]:
    """Bind the VLM-selected bearing to the original scene slot on the video call."""
    from jiuwenswarm.server.runtime.designer.handlers.common import canvas_output_dir
    from jiuwenswarm.server.runtime.designer.pipeline.reference_binding import reindex_slots, scene_slot

    attached = reindex_slots(slots, overrides["reference_images"] or [])
    scene = scene_slot(attached)
    source = next((n for n in ctx.graph.get("nodes", []) if scene and n["id"] == scene.node_id), {})
    select_view = bool(
        scene and not overrides.get("first_frame")
        and (source.get("config") or {}).get("scene_sheet_layout") == "four_bearings"
    )
    staging = await scene_staging(ctx, node, prompt, scene.path if scene else None, select_view=select_view)
    if select_view and staging:
        header, _, body = staging.partition("\n")
        match = re.fullmatch(r"VIEW\s*=\s*(TL|TR|BL|BR|FULL)", header.strip(), re.IGNORECASE)
        if match:
            if not body.strip():
                raise ValueError("Vision selected a scene view without describing the shot")
            staging = body.strip()
            view = match[1].upper()
            if view != "FULL":
                panel = await asyncio.to_thread(_crop_scene_view, scene.path, view, canvas_output_dir(ctx.graph))
                attached[scene.index - 1] = replace(scene, path=panel)
                paths = list(overrides["reference_images"])
                paths[scene.index - 1] = str(panel)
                overrides["reference_images"] = paths
    return staging, attached
