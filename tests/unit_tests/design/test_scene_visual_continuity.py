# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Scheduling, frame sampling and prompt handoff for adjacent shots of a scene."""

import io
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from jiuwenswarm.server.runtime.design.graph_compiler import _topo_order, _waves
from jiuwenswarm.server.runtime.designer.pipeline import scene_continuity as continuity


def clip(index, scene=None):
    cfg = {"pipeline": "clip", "clip_index": index}
    if scene:
        cfg["scene_id"] = scene
    return {"id": f"shot{index}", "type": "video", "config": cfg}


def test_interleaved_locations_schedule_in_parallel_without_changing_bindings():
    graph = {"nodes": [clip(3, "yard"), clip(2, "hall"), clip(1, "yard"), clip(4, "hall")], "edges": []}
    scheduled = continuity.scheduled_graph(graph)
    order = _topo_order(scheduled)
    waves = _waves(scheduled, order, set(order), set())
    assert [set(wave) for wave in waves] == [{"shot1", "shot2"}, {"shot3", "shot4"}]
    assert continuity.scene_predecessors(graph) == {"shot3": "shot1", "shot4": "shot2"}
    assert graph["edges"] == []


def test_shared_plate_and_ambiguous_unwired_shot():
    scenes = [{"id": name, "type": "image", "config": {"pipeline": "scene"}} for name in ("hall", "yard")]
    graph = {"nodes": scenes + [clip(1), clip(2), clip(3)], "edges": [
        {"source": "hall", "target": "shot1"}, {"source": "hall", "target": "shot3"},
    ]}
    assert continuity.scene_predecessors(graph) == {"shot3": "shot1"}


@pytest.mark.asyncio
async def test_first_shot_does_not_require_model():
    node = clip(1, "room")
    ctx = SimpleNamespace(graph={"nodes": [node]})
    assert await continuity.scene_staging(ctx, node, "Wide view") == ""


@pytest.mark.asyncio
async def test_missing_render_blocks_continuation(monkeypatch):
    from jiuwenswarm.server.runtime.designer.handlers import common
    nodes = [clip(1, "room"), clip(2, "room")]
    monkeypatch.setattr(common, "node_output_video_paths", lambda ctx, parent: [])
    with pytest.raises(ValueError, match="Render shot1"):
        await continuity.scene_staging(SimpleNamespace(graph={"nodes": nodes}), nodes[1], "Reverse angle")


def test_sampling_keeps_real_final_frame(tmp_path):
    import imageio_ffmpeg
    path = tmp_path / "turn.mp4"
    writer = imageio_ffmpeg.write_frames(str(path), (32, 32), fps=12)
    writer.send(None)
    try:
        for color in [(255, 0, 0)] * 23 + [(0, 255, 0)]:
            writer.send(bytes(color) * (32 * 32))
    finally:
        writer.close()
    sheet = Image.open(io.BytesIO(continuity.frame_sheet(path)))
    assert sheet.getpixel((224, 168))[0] > 220
    assert sheet.getpixel((1120, 1176))[1] > 220


@pytest.mark.asyncio
async def test_frames_and_new_shot_reach_canvas_model(monkeypatch):
    from jiuwenswarm.server.runtime.designer import model_tools
    from jiuwenswarm.server.runtime.designer.handlers import common
    from jiuwenswarm.server.jiuwenmate.media import vision_runtime
    nodes = [clip(1, "room"), clip(2, "road"), clip(3, "room")]
    graph = {"nodes": nodes, "metadata": {"model_id": "canvas-vision"}}
    def paths(ctx, parent):
        assert parent == "shot1"
        return ["actual.mp4"]
    monkeypatch.setattr(common, "node_output_video_paths", paths)
    monkeypatch.setattr(vision_runtime, "resolve_vision_config", lambda: None)
    monkeypatch.setattr(continuity, "frame_sheet", lambda path: b"frames")
    model = AsyncMock(return_value={"ok": True, "text": "Mara stands behind the bench."})
    monkeypatch.setattr(model_tools, "call_model_tool", model)
    text = await continuity.scene_staging(SimpleNamespace(graph=graph), nodes[2], "Track the doorway", scene_image="hall.jpg")
    assert text == "Mara stands behind the bench."
    args = model.await_args.kwargs
    assert args["prompt"] == "Track the doorway"
    assert args["images"] == ["data:image/jpeg;base64,ZnJhbWVz", "hall.jpg"]
    assert args["preferred_model"] == "canvas-vision"


def test_reverse_dependency_fails_before_render():
    graph = {"nodes": [clip(1, "hall"), clip(2, "hall")],
             "edges": [{"source": "shot2", "target": "shot1"}]}
    with pytest.raises(ValueError, match="conflicts with canvas ordering"):
        continuity.scheduled_graph(graph)


def test_user_edit_and_dialogue_survive_visual_staging():
    from jiuwenswarm.server.runtime.designer.pipeline.wan_call_locks import apply_wan_call_locks

    cfg = {"prompt_origin": "user", "user_edit_prompt": "Move the camera behind Ruth.",
           "speech_line": "Thank you."}
    prompt = apply_wan_call_locks("Move the camera behind Ruth.", cfg=cfg,
                                  scene_staging="Ruth holds the folded note by the window.")
    assert "Move the camera behind Ruth." in prompt
    assert "Thank you." in prompt
    assert "Ruth holds the folded note by the window." in prompt


def test_clip_role_on_still_image_does_not_schedule_video_handoff():
    still = {**clip(1, "hall"), "type": "image"}
    assert continuity.scene_predecessors({"nodes": [still, clip(2, "hall")]}) == {}


def test_visual_rewrite_replaces_conflicting_generated_draft():
    from jiuwenswarm.server.runtime.designer.pipeline.wan_call_locks import apply_wan_call_locks
    sent = apply_wan_call_locks("Old camera looks at the board.", scene_staging="From the board, face the window.")
    assert sent == "From the board, face the window."


def test_scene_master_layout_reaches_image_call_once():
    from jiuwenswarm.server.runtime.designer.pipeline.wan_call_locks import apply_image_call_locks
    cfg = {"is_scene_master": True}
    sent = apply_image_call_locks("A chapel with a blue door.", cfg=cfg)
    assert "BEHIND the original camera" in sent
    assert apply_image_call_locks(sent, cfg=cfg) == sent
    assert apply_image_call_locks("One frontal elevation", cfg={"user_edit_prompt": "One frontal elevation",
                                 "is_scene_master": True}) == "One frontal elevation"


@pytest.mark.asyncio
@pytest.mark.parametrize("selected,color", [
    ("TL", (255, 0, 0)), ("TR", (0, 255, 0)), ("BL", (0, 0, 255)), ("BR", (255, 255, 255)),
    ("FULL", None),
])
async def test_selected_bearing_replaces_only_attached_scene(tmp_path, monkeypatch, selected, color):
    from jiuwenswarm.server.runtime.designer.handlers import common
    from jiuwenswarm.server.runtime.designer.pipeline.reference_binding import ReferenceSlot

    card = tmp_path / "room.png"
    sheet = Image.new("RGB", (101, 75))
    for box, fill in [((0, 0, 50, 37), "red"), ((50, 0, 101, 37), "lime"),
                      ((0, 37, 50, 75), "blue"), ((50, 37, 101, 75), "white")]:
        sheet.paste(fill, box)
    from PIL.PngImagePlugin import PngInfo
    metadata = PngInfo()
    metadata.add_text("workswarm_scene_layout", "four_bearings")
    sheet.save(card, pnginfo=metadata)
    scene = {"id": "plate", "config": {"scene_sheet_layout": "four_bearings"}}
    ctx = SimpleNamespace(graph={"nodes": [scene]})
    slots = [ReferenceSlot(1, "character", "Ruth", tmp_path / "ruth.png"),
             ReferenceSlot(2, "scene", "Classroom", card, "plate")]
    overrides = {"reference_images": [str(s.path) for s in slots], "first_frame": None}
    model = AsyncMock(return_value=f"VIEW={selected}\nFrom the door look toward the windows.")
    monkeypatch.setattr(continuity, "scene_staging", model)
    monkeypatch.setattr(common, "canvas_output_dir", lambda graph: tmp_path)
    prompt, bound = await continuity.stage_clip_references(ctx, clip(2), "Reverse", slots, overrides)
    assert model.await_args.kwargs == {"select_view": True}
    assert prompt == "From the door look toward the windows."
    assert bound[0] == slots[0]
    assert bound[1].role == "scene" and bound[1].index == 2
    assert overrides["reference_images"] == [str(slot.path) for slot in bound]
    if color:
        with Image.open(bound[1].path) as image:
            assert all(abs(a - b) <= 2 for a,b in zip(image.getpixel((10, 10)), color))
        assert bound[1].path != card
    else:
        assert bound[1].path == card
    with Image.open(card) as original:
        assert original.size == (101, 75)


@pytest.mark.asyncio
async def test_user_supplied_scene_preserves_full_image(monkeypatch, tmp_path):
    from jiuwenswarm.server.runtime.designer.pipeline.reference_binding import ReferenceSlot
    upload = tmp_path / "landscape.jpg"
    ctx = SimpleNamespace(graph={"nodes": [{"id": "scene", "config": {}}]})
    slot = ReferenceSlot(1, "scene", "Landscape", upload, "scene")
    model = AsyncMock(return_value="Track along the road.")
    monkeypatch.setattr(continuity, "scene_staging", model)
    overrides = {"reference_images": [str(upload)], "first_frame": None}
    assert await continuity.stage_clip_references(ctx, clip(2), "Track", [slot], overrides) == (
        "Track along the road.", [slot],
    )
    assert model.await_args.kwargs == {"select_view": False}

def test_panorama_projects_four_distinct_bearings_and_wraps_meridian(tmp_path):
    import numpy as np
    from jiuwenswarm.server.runtime.designer.pipeline import location_views as views

    source = tmp_path / "location.png"
    img = Image.new("RGB", (800, 400))
    # The back wall spans the two sides of a seamless source panorama.
    for x, color in [(0, "blue"), (100, "lime"), (300, "red"), (500, "white"), (700, "blue")]:
        img.paste(color, (x, 0, min(x + 200, 800), 400))
    img.save(source)
    result = views._save_verified_card(source, "PANORAMA")
    assert result != source and views.verified_bearings(result)
    assert not views.verified_bearings(source)
    with Image.open(result) as sheet:
        w, h = sheet.size
        centers = [sheet.getpixel((w * x // 4, h * y // 4)) for y in (1, 3) for x in (1, 3)]
        assert centers == [(255, 0, 0), (255, 255, 255), (0, 0, 255), (0, 255, 0)]
        assert np.array(sheet).dtype == np.uint8


def test_repeated_grid_and_broken_panorama_seam_retain_single_source(tmp_path):
    from jiuwenswarm.server.runtime.designer.pipeline import location_views as views
    card = tmp_path / "room.png"
    frame = Image.new("RGB", (160, 80), "white")
    frame.save(card)
    assert views._save_verified_card(card, "GRID") == card
    frame.paste("black", (0, 0, 10, 80))
    frame.save(card)
    assert views._save_verified_card(card, "PANORAMA") == card


@pytest.mark.asyncio
async def test_review_follows_scene_predecessor_and_persists_observed_state(tmp_path, monkeypatch):
    from jiuwenswarm.server.runtime.designer.handlers import common
    nodes = [clip(1, "hall"), clip(2, "garden"), clip(3, "hall")]
    ctx = SimpleNamespace(graph={"nodes": nodes}, emit_activity=None)
    video = tmp_path / "shot3.mp4"
    def outputs(ctx, parent):
        assert parent == "shot1"
        return [tmp_path / "shot1.mp4"]
    monkeypatch.setattr(common, "node_output_video_paths", outputs)
    monkeypatch.setattr(continuity, "frame_sheet", lambda p: p.name.encode())
    model = AsyncMock(return_value="Eli holds one bag at the gate.")
    monkeypatch.setattr(continuity, "continuity_vision", model)
    await continuity.review_rendered_cut(ctx, nodes[2], video, "Reverse", [])
    record = continuity._read_cut_record(video)
    assert record["predecessor"] == "shot1"
    assert record["observations"] == "Eli holds one bag at the gate."
    assert len(model.await_args.args[-1]) == 2
    model.reset_mock()
    await continuity.review_rendered_cut(ctx, nodes[1], tmp_path / "garden.mp4", "Wide", [])
    model.assert_not_awaited()
