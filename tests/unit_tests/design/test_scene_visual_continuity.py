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
