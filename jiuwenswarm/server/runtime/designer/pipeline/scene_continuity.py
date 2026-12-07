# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Schedule a visual handoff between shots belonging to one scene."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import re
from dataclasses import replace
from tempfile import NamedTemporaryFile

logger = logging.getLogger(__name__)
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


def _clip_frames(video: Path, output_params=()):
    """Retry a local FFmpeg metadata read once before yielding any frames."""
    import imageio_ffmpeg

    for attempt in range(2):
        reader = imageio_ffmpeg.read_frames(
            str(video), input_params=["-threads", "2", "-filter_threads", "1"],
            output_params=[*output_params, "-threads", "1"],
        )
        try:
            try:
                metadata = next(reader)
            except OSError as exc:
                if attempt or not str(exc).startswith("Could not load meta information"):
                    raise
                continue
            yield metadata
            yield from reader
            return
        finally:
            reader.close()


def frame_sheet(video: Path) -> bytes:
    """Decode in presentation order and keep samples across the clip plus its final frame."""
    from PIL import Image

    width, height = 448, 336
    size = (width, height)
    reader = _clip_frames(video, [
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


def _detail_frame(video: Path) -> bytes:
    """Keep the exposed edge and small props readable outside the reduced frame sheet."""
    reader = _clip_frames(video)
    try:
        meta = next(reader)
        index = max(0, round(meta["fps"] * meta["duration"] * 0.7))
        from PIL import Image
        raw = None
        for i, raw in enumerate(reader):
            if i >= index:
                break
        if raw is None:
            raise ValueError("No frame available for the detail review")
        image = Image.frombytes("RGB", meta["size"], raw)
        image.thumbnail((1440, 1440))
        out = io.BytesIO()
        image.save(out, "JPEG", quality=92)
        return out.getvalue()
    finally:
        reader.close()


async def scene_staging(
    ctx: NodeExecutionContext, node: DesignerGraphNode, prompt: str, scene_image: Path | None = None,
    *, select_view: bool = False,
) -> str:
    parent = scene_predecessors(ctx.graph).get(node["id"])
    if not parent:
        return ""
    from jiuwenswarm.server.runtime.designer.handlers.common import node_output_video_paths

    paths = node_output_video_paths(ctx, parent)
    if not paths:
        raise ValueError(f"Render {parent} before continuing its scene in {node['id']}")
    from jiuwenswarm.server.runtime.designer.pipeline.video_prompt_practice import resolve_user_origin_prompt
    from jiuwenswarm.server.runtime.designer.pipeline.wan_call_locks import visible_staging_prompt

    cfg = node.get("config") or {}
    edit = resolve_user_origin_prompt(cfg)
    if not edit:
        intent = "\n".join(s for s in (cfg.get("camera"), cfg.get("clip_action")) if isinstance(s, str) and s)
        prompt = visible_staging_prompt(prompt + ("\nStoryboard:\n" + intent if intent else ""), cfg, clip=True)
        if cfg.get("user_beat"):
            prompt += "\nAuthoritative user beat; it overrides any conflicting generated actions, counts and transfers:\n" + cfg["user_beat"]
    prior_state = _read_cut_record(Path(paths[0]))
    if prior_state.get("observations"):
        prompt += "\n\nObserved ending and continuity review of the preceding same-scene shot:\n" + prior_state["observations"]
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
        "Correct discrepancies with the storyboard in the prior footage. Reserve the leads' identifying "
        "clothes for the leads. Describe vacant areas by their visible surface and background people by "
        "the seats or landmarks they occupy. For partial figures specify which body parts are visible. "
        "For a reverse, a single-view reference establishes materials, not framing. "
        "Keep partial bodies hidden behind the specified landmark. Preserve object color, condition, "
        "quantity and who holds each item, until the requested action actually changes it. "
        "Preserve age, clothes, style, audio and exact dialogue of the authored next shot. Do not add "
        "speakers or repeat earlier actions. Include the intended action and ending as well as the "
        "opening. Show any transfer on camera before ownership changes. Give each entering person "
        "their own identity, including unnamed people; keep exited people out until their planned return. "
        "Carry one instance of each movable prop. Return only concise, filmable prose. Use uncertain details only if the brief supplies them."
    )
    if edit:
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
        )
        candidates = bool(scene_image and Path(scene_image).name.endswith(".candidates.jpg"))
        if candidates:
            system += (
                "These panels are candidate photographs. Their quadrant order does not establish their facing. "
                "Choose a panel ONLY if its actual landmarks and camera direction match this shot. For a "
                "reverse, require a new wall or entrance in view. If none qualifies, return VIEW=FULL "
                "and describe the intended camera using the forward reference for materials only."
            )
        elif prior_state.get("view") in ("TL", "TR", "BL", "BR"):
            last = prior_state["view"]
            opposite = {"TL": "BL", "BL": "TL", "TR": "BR", "BR": "TR"}[last]
            system += (
                f" The previous shot used {last}. For a requested reverse, choose {opposite}. "
                "For a continuous same-angle cut, keep its original bearing."
            )
    draft = await continuity_vision(ctx, system, prompt, images)
    if edit or not (ctx.graph.get("metadata") or {}).get("director_composed_on_bootstrap"):
        return draft
    return await _check_shot_staging(ctx, cfg, draft, images, select_view)


async def _check_shot_staging(
    ctx, cfg: dict, draft: str, images: list[str], select_view: bool, *, opening: bool = False,
) -> str:
    """Reconcile generated instructions against the actual images before spending a video render."""
    view_rule = (
        "Begin with one line VIEW=TL, TR, BL, BR or FULL using the syntax VIEW=TL. "
        "Select the panel by the landmarks actually visible from the required position. "
        "Use FULL if no candidate has the intended bearing. "
        if select_view else ""
    )
    image_roles = ("The only image is the location card for this opening. " if opening else
                   "The first image shows the preceding same-location clip in temporal order. "
                   "The optional second image shows the location. ")
    instructions = (
        "Independently check a video director's proposed shot. " + image_roles +
        "The user's beat is authoritative. Treat the generated camera and constraints as drafts. "
        "Reconcile the camera origin, the landmarks behind the lens, and those across the room. "
        "A camera at an opening cannot also see its own frame from across the room. Keep prop design "
        "and furniture in world coordinates; a new shot may change the contents or owner of an item. "
        "Retain occupied rows wherever the camera sees them and keep deliberately vacant places clear. "
        "A departure already completed happens before frame one. For partial visibility list exactly "
        "what protrudes and what the foreground edge conceals, including the object's visible extent. "
        "Place hands, receivers and the contact surface in view during the transfer. For a threshold "
        "crossing or change of prop state, show the beginning, physical contact and completed endpoint "
        "within the available time. Preserve identity, costume, exact dialogue and valid shot-specific "
        "facts. If the proposed view and prose satisfy these tests return exactly KEEP. Otherwise "
        "return a complete corrected video prompt in the original language. " + view_rule
    )
    if opening and select_view:
        instructions += " The draft has no approved panel yet: always return a VIEW line and complete prompt."
    facts = {key: cfg[key] for key in ("user_beat", "camera", "clip_action", "visible_constraints",
                                       "crowd_lock", "fragment_only_cast") if cfg.get(key)}
    response = await continuity_vision(ctx, instructions, json.dumps(facts, ensure_ascii=False)
                                       + "\nProposed shot:\n" + draft, images)
    return draft if response.strip() == "KEEP" else response.strip()


async def continuity_vision(ctx, system: str, prompt: str, images: list[str]) -> str:
    from openai import AsyncOpenAI
    from jiuwenswarm.server.jiuwenmate.media.vision_runtime import resolve_vision_config

    config = resolve_vision_config()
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
        raise ValueError("Vision returned no continuity description")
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
        kind = "candidate" if source.name.endswith(".candidates.jpg") else "view"
        with NamedTemporaryFile(dir=output_dir, prefix=f"scene_{kind}_{view}_", suffix=".jpg",
                                delete=False) as output:
            panel.save(output, "JPEG", quality=95)
            return Path(output.name)


def _crowd_reference_source(ctx, node):
    """Follow only this location to the first visible group after its last exit."""
    from jiuwenswarm.server.runtime.designer.pipeline.clip_story_state import infer_crowd_state

    if infer_crowd_state(node.get("config") or {})["disposition"] not in {"in_frame", "background_hold"}:
        return None
    parents = scene_predecessors(ctx.graph)
    nodes = {n["id"]: n for n in ctx.graph.get("nodes") or []}
    parent = parents.get(node["id"])
    anchor = None
    while parent:
        state = infer_crowd_state(nodes[parent].get("config") or {})["disposition"]
        if state in {"exited", "empty"}:
            break
        if state in {"in_frame", "background_hold", "returned"}:
            anchor = parent
        if state == "returned":
            break
        parent = parents.get(parent)
    return anchor


def _crowd_still(video: Path, directory: Path, *, at_end: bool = False) -> Path:
    from PIL import Image

    reader = _clip_frames(video, ["-vf", "scale=768:-2"])
    try:
        meta = next(reader)
        raw = next(reader, None)
        if raw is None:
            raise ValueError("No frame available for the background group reference")
        if at_end:
            for frame_bytes in reader:
                raw = frame_bytes
        frame = Image.frombytes("RGB", meta["size"], raw)
    finally:
        reader.close()
    with NamedTemporaryFile(dir=directory, prefix="crowd_reference_", suffix=".jpg", delete=False) as output:
        frame.save(output, "JPEG", quality=90)
        return Path(output.name)


async def _add_crowd_reference(ctx, node, attached, overrides):
    from jiuwenswarm.server.runtime.designer.handlers.common import canvas_output_dir, node_output_video_paths
    from jiuwenswarm.server.runtime.designer.pipeline.model_capacity import active_video_capacity
    from jiuwenswarm.server.runtime.designer.pipeline.reference_binding import ReferenceSlot
    from jiuwenswarm.server.runtime.designer.pipeline.video_prompt_practice import resolve_user_origin_prompt

    if overrides.get("first_frame") or resolve_user_origin_prompt(node.get("config") or {}):
        return
    anchor = _crowd_reference_source(ctx, node)
    if not anchor:
        return
    capacity = active_video_capacity()
    if not capacity.supports_reference_images or len(attached) >= capacity.max_reference_images:
        return
    paths = node_output_video_paths(ctx, anchor)
    if paths:
        from jiuwenswarm.server.runtime.designer.pipeline.clip_story_state import infer_crowd_state

        source = next(n for n in ctx.graph["nodes"] if n["id"] == anchor)
        returned = infer_crowd_state(source.get("config") or {})["disposition"] == "returned"
        try:
            path = await asyncio.to_thread(_crowd_still, paths[0], canvas_output_dir(ctx.graph), at_end=returned)
        except (OSError, RuntimeError, ValueError):
            logger.warning("Could not read the optional background group reference from %s", anchor, exc_info=True)
            return
        attached.append(ReferenceSlot(len(attached) + 1, "other",
                                     "established background group and placement only, use the storyboard camera",
                                     path, anchor))
        overrides["reference_images"] = [str(slot.path) for slot in attached]


def _bind_visible_cast(ctx, node, slots, overrides):
    """Use the authored fragment description, reserving the portrait for the actor's reveal."""
    from jiuwenswarm.server.runtime.designer.pipeline.video_prompt_practice import resolve_user_origin_prompt

    cfg = node.get("config") or {}
    fragments = cfg.get("fragment_only_cast")
    if not isinstance(fragments, dict) or not fragments:
        return slots
    if (overrides.get("first_frame") or cfg.get("reference_call_mode") or resolve_user_origin_prompt(cfg)
            or not (ctx.graph.get("metadata") or {}).get("director_composed_on_bootstrap")):
        return slots
    ids = {cid for cid, detail in fragments.items() if isinstance(detail, str) and detail.strip()}
    portraits = set()
    for source in ctx.graph.get("nodes") or []:
        conf = source.get("config") or {}
        if (node_pipeline(source) == "character" and conf.get("character_id") in ids
                and not conf.get("combined_cast") and not conf.get("user_reference_path")):
            portraits.add(source["id"])
    kept = [slot for slot in slots if slot.role != "character" or slot.node_id not in portraits]
    if not kept or len(kept) == len(slots):
        return slots
    overrides["reference_images"] = [str(slot.path) for slot in kept]
    return [replace(slot, index=i) for i, slot in enumerate(kept, 1)]


async def stage_clip_references(
    ctx: NodeExecutionContext, node: DesignerGraphNode, prompt: str, slots: list[ReferenceSlot],
    overrides: dict,
) -> tuple[str, list[ReferenceSlot]]:
    """Bind the VLM-selected bearing to the original scene slot on the video call."""
    from jiuwenswarm.server.runtime.designer.handlers.common import canvas_output_dir
    from jiuwenswarm.server.runtime.designer.pipeline.reference_binding import reindex_slots, scene_slot

    attached = reindex_slots(slots, overrides["reference_images"] or [])
    attached = _bind_visible_cast(ctx, node, attached, overrides)
    scene = scene_slot(attached)
    from jiuwenswarm.server.runtime.designer.pipeline.location_views import verified_bearings

    sheet = scene.path if scene else None
    candidates = None
    if sheet and sheet.name.startswith("location_front_") and not overrides.get("first_frame"):
        options = sheet.with_suffix(".candidates.jpg")
        if options.is_file():
            candidates = options
    select_view = bool(sheet and not overrides.get("first_frame") and (candidates or verified_bearings(sheet)))
    staging = await scene_staging(ctx, node, prompt, candidates or sheet, select_view=select_view)
    cfg = node.get("config") or {}
    if (not staging and sheet and not overrides.get("first_frame")
            and (ctx.graph.get("metadata") or {}).get("director_composed_on_bootstrap")):
        from jiuwenswarm.server.runtime.designer.pipeline.video_prompt_practice import resolve_user_origin_prompt
        from jiuwenswarm.server.runtime.designer.pipeline.wan_call_locks import visible_staging_prompt

        if not resolve_user_origin_prompt(cfg):
            draft = visible_staging_prompt(prompt, cfg, clip=True)
            staging = await _check_shot_staging(ctx, cfg, draft, [str(candidates or sheet)],
                                               select_view, opening=True)
    await _add_crowd_reference(ctx, node, attached, overrides)
    if not select_view:
        return staging, attached
    facing = str((node.get("config") or {}).get("view_key") or "").lower()
    view = {"front": "TL", "right": "TR", "back": "BL", "left": "BR"}.get(facing, "TL")
    if candidates:
        view = None
    if staging:
        header, _, body = staging.partition("\n")
        match = re.fullmatch(r"VIEW\s*=\s*(TL|TR|BL|BR|FULL)", header.strip(), re.IGNORECASE)
        if match:
            if not body.strip():
                raise ValueError("Vision selected a scene view without describing the shot")
            staging = body.strip()
            if match[1].upper() != "FULL":
                view = match[1].upper()
    # Even a malformed reply must not pass a four-panel composite to a single shot.
    if view is None:
        return staging, attached
    panel = await asyncio.to_thread(_crop_scene_view, candidates or sheet, view, canvas_output_dir(ctx.graph))
    attached[scene.index - 1] = replace(scene, path=panel)
    overrides["reference_images"] = [str(slot.path) for slot in attached]
    return staging, attached


def _read_cut_record(video: Path) -> dict:
    try:
        record = json.loads(video.with_suffix(".continuity.json").read_text("utf-8"))
        return record if isinstance(record, dict) else {}
    except (OSError, ValueError):
        return {}


_CUT_CHECKS = ("background_people", "identity", "empty_or_occupied_space", "camera", "occlusion", "prop_custody")


def _cut_assessment(reply: str, *, require_frames: bool = False) -> dict:
    """Incomplete evidence stays unverified, including responses from older vision models."""
    try:
        data = json.loads(reply.removeprefix("```json").removesuffix("```").strip())
    except ValueError:
        data = {}
    if not isinstance(data, dict) or not isinstance(data.get("checks"), dict):
        return {"review_status": "unverified", "observations": reply}
    checks = {}
    for category in _CUT_CHECKS:
        check = data["checks"].get(category)
        if not isinstance(check, dict):
            continue
        verdict, evidence = check.get("verdict"), check.get("evidence")
        if verdict in ("pass", "fail", "uncertain", "inapplicable") and isinstance(evidence, str) and evidence.strip():
            frames = check.get("frames")
            grounded = isinstance(frames, list) and bool(frames) and all(
                isinstance(frame, int) and not isinstance(frame, bool) and 1 <= frame <= 12 for frame in frames
            )
            if require_frames and verdict == "pass" and not grounded:
                verdict = "uncertain"
            checks[category] = {"verdict": verdict, "evidence": evidence.strip()}
            if grounded:
                checks[category]["frames"] = frames
    failures = [key for key, check in checks.items() if check["verdict"] == "fail"]
    uncertain = len(checks) != len(_CUT_CHECKS) or any(c["verdict"] == "uncertain" for c in checks.values())
    status = "issues_found" if failures else "unverified" if uncertain or not any(
        c["verdict"] == "pass" for c in checks.values()
    ) else "passed"
    lines = [str(data.get("end_state") or ""), str(data.get("exits_transfers") or "")]
    lines.extend(f"{key}: {checks[key]['evidence']}" for key in failures)
    return {"review_status": status, "checks": checks, "observations": "\n".join(filter(None, lines))}


async def review_rendered_cut(ctx, node, video: Path, prompt: str, slots) -> None:
    """Publish an observation of the actual render and carry it to the next same-scene shot."""
    parents = scene_predecessors(ctx.graph)
    nid = node["id"]
    standalone_directed_shot = (
        (ctx.graph.get("metadata") or {}).get("director_composed_on_bootstrap")
        and node_pipeline(node) == "clip" and node.get("type") == "video"
    )
    if nid not in parents and nid not in parents.values() and not standalone_directed_shot:
        return
    from jiuwenswarm.server.runtime.designer.handlers.common import node_output_video_paths
    from jiuwenswarm.server.runtime.designer.pipeline.reference_binding import scene_slot

    scene = scene_slot(slots)
    view_match = re.match(r"scene_view_(TL|TR|BL|BR)_", scene.path.name) if scene else None
    record = {"shot": nid, "predecessor": parents.get(nid), "view": view_match[1] if view_match else None}
    if scene and (candidate := re.match(r"scene_candidate_(TL|TR|BL|BR)_", scene.path.name)):
        record["candidate_panel"] = candidate[1]
    emit = getattr(ctx, "emit_activity", None)
    try:
        paths = node_output_video_paths(ctx, parents[nid]) if nid in parents else []
        media = [Path(paths[0]), video] if paths else [video]
        images = []
        for source in media:
            jpeg = await asyncio.to_thread(frame_sheet, source)
            images.append("data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"))
        if scene:
            images.append(str(scene.path))
        sequence = ("First image is the earlier same-scene clip, second is the new render."
                    if paths else "First image is the opening render.")
        cfg = node.get("config") or {}
        if cfg.get("fragment_only_cast"):
            detail = await asyncio.to_thread(_detail_frame, video)
            images.append("data:image/jpeg;base64," + base64.b64encode(detail).decode("ascii"))
            sequence += " The last image enlarges a frame from the new shot to inspect the exposed fragment."
        from jiuwenswarm.server.runtime.designer.pipeline.video_prompt_practice import resolve_user_origin_prompt
        from jiuwenswarm.server.runtime.designer.pipeline.wan_call_locks import visible_staging_prompt

        authored = resolve_user_origin_prompt(cfg) or visible_staging_prompt(
            "\n".join(str(cfg[key]) for key in ("camera", "clip_action") if cfg.get(key)), cfg, clip=True,
        )
        response = await continuity_vision(
            ctx, sequence + " Each clip is in reading order ending at its last occupied cell. "
            "A supplied location reference follows the clip sheets. Score the new render against the storyboard. "
            "Check occupied seats in visible rows, changes in distinctive clothing, clear areas that gained "
            "equipment, position of fixed landmarks across a reverse, exactly which body parts are exposed, "
            "and prop count and ownership before and after a transfer. Distinguish a crop from an exit. "
            "Return JSON with end_state, exits_transfers, and checks. In checks give each of "
            + ", ".join(_CUT_CHECKS) + " its own object with verdict (pass, fail, uncertain or inapplicable) "
            "and evidence in the story language. For each pass also give frames, a JSON array of 1-based cell numbers from the NEW clip sheet showing the evidence. An invisible landmark or tiny "
            "prop cannot establish a pass. For the camera identify one actual wall or landmark across "
            "the lens and compare it with the requested bearing. For occlusion name the most exposed "
            "body part and how much of each accessory can be seen. For custody identify the owners "
            "before, during contact and after the transfer; for a latch or threshold identify frames "
            "on both sides of the change. Use uncertain when this evidence cannot be seen. The text of "
            "the generation prompt is never visual evidence. Judge the user beat above the draft. "
            "Use inapplicable only when the shot has no such requirement.",
            f"Authored shot:\n{authored}\n\nGeneration prompt:\n{prompt}", images,
        )
        record.update(_cut_assessment(response, require_frames=True))
        if callable(emit):
            emit("stage", f"{record['review_status']}: {record['observations']}"[:1800], "scene_continuity")
    except Exception as exc:
        record["review_status"] = "unavailable"
        logger.warning("Visual review unavailable for %s: %s", nid, type(exc).__name__)
        if callable(emit):
            emit("stage", "Rendered clip retained. Visual continuity review unavailable.", "scene_continuity")
    try:
        with NamedTemporaryFile(dir=video.parent, mode="w", encoding="utf-8", delete=False) as output:
            json.dump(record, output, ensure_ascii=False)
        Path(output.name).replace(video.with_suffix(".continuity.json"))
    except OSError:
        logger.warning("Could not persist visual review for %s", nid, exc_info=True)
