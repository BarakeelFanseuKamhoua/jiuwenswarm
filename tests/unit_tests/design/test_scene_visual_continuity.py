# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Scheduling, frame sampling and prompt handoff for adjacent shots of a scene."""

import io
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from jiuwenswarm.server.runtime.design.graph_compiler import _topo_order, _waves
from jiuwenswarm.server.runtime.designer.pipeline import scene_continuity as continuity


@pytest.mark.parametrize("failures,expected_attempts", [(1, 2), (2, 2), (0, 1)])
def test_frame_reader_retries_only_before_delivering_metadata(monkeypatch, tmp_path, failures, expected_attempts):
    import imageio_ffmpeg

    attempts = []
    closed = []

    def read_frames(*args, **kwargs):
        attempts.append(args[0])
        try:
            if len(attempts) <= failures:
                raise OSError("Could not load meta information\n=== stderr ===")
            yield {"fps": 24}
            if not failures:
                raise OSError("failed while reading pixels")
            yield b"frame"
        finally:
            closed.append(True)

    monkeypatch.setattr(imageio_ffmpeg, "read_frames", read_frames)
    reader = continuity._clip_frames(tmp_path / "clip.mp4")
    if failures == 1:
        assert list(reader) == [{"fps": 24}, b"frame"]
    else:
        with pytest.raises(OSError, match="meta information" if failures else "reading pixels"):
            list(reader)
    assert len(attempts) == len(closed) == expected_attempts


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
    with Image.open(io.BytesIO(continuity._detail_frame(path))) as detail:
        assert detail.size == (32, 32)
    with Image.open(continuity._crowd_still(path, tmp_path, at_end=True)) as returned:
        assert returned.getpixel((30, 30))[1] > 220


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
    ("FULL", (255, 0, 0)),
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


def test_repeated_grid_and_broken_panorama_seam_provide_a_single_flat_view(tmp_path):
    from jiuwenswarm.server.runtime.designer.pipeline import location_views as views
    card = tmp_path / "room.png"
    frame = Image.new("RGB", (160, 80), "white")
    frame.save(card)
    fallback = views._save_verified_card(card, "GRID")
    assert not views.verified_bearings(fallback)
    with Image.open(fallback) as cropped:
        assert cropped.size == (80, 40)
    frame.paste("black", (0, 0, 10, 80))
    frame.save(card)
    fallback = views._save_verified_card(card, "PANORAMA")
    assert not views.verified_bearings(fallback)
    with Image.open(fallback) as cropped:
        assert cropped.size == (128, 72)
        assert cropped.getpixel((64, 36)) == (255, 255, 255)


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["TR", "FULL", "invalid"])
async def test_partial_grid_sends_only_a_supported_view_or_the_safe_forward_photo(tmp_path, monkeypatch, selection):
    from jiuwenswarm.server.runtime.designer.handlers import common
    from jiuwenswarm.server.runtime.designer.pipeline import location_views as views
    from jiuwenswarm.server.runtime.designer.pipeline.reference_binding import ReferenceSlot
    raw = tmp_path / "grid.png"
    grid = Image.new("RGB", (240, 120), "red")
    grid.paste("blue", (120, 0, 240, 60))
    grid.save(raw)
    card = views._save_verified_card(raw, "UNVERIFIED_GRID")
    assert not views.verified_bearings(card)
    slot = ReferenceSlot(1, "scene", "Library", card)
    overrides = {"reference_images": [str(card)], "first_frame": None}
    model = AsyncMock(return_value=f"VIEW={selection}\nFrom the desk, face the door.")
    monkeypatch.setattr(continuity, "scene_staging", model)
    monkeypatch.setattr(common, "canvas_output_dir", lambda g: tmp_path)
    _, bound = await continuity.stage_clip_references(SimpleNamespace(graph={"nodes": []}), clip(2), "Reverse", [slot], overrides)
    assert model.await_args.args[3] == card.with_suffix(".candidates.jpg")
    assert overrides["reference_images"] == [str(bound[0].path)]
    if selection == "TR":
        assert bound[0].path.name.startswith("scene_candidate_TR_")
        with Image.open(bound[0].path) as selected:
            assert selected.getpixel((30, 30))[2] > 245
    else:
        assert bound[0].path == card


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


def test_rumor_scene_occupancy_survives_a_visual_rewrite():
    from jiuwenswarm.server.runtime.designer.pipeline.wan_call_locks import apply_wan_call_locks

    cfg = {"crowd_lock": {"present": True, "density": "a dozen"},
           "visible_constraints": "Only one mustard sweater. The aisle seat stays empty."}
    actual = apply_wan_call_locks("The class waits.", scene_staging="Eli slides the note.", cfg=cfg)
    assert "a dozen" in actual and "Only one mustard sweater" in actual
    assert apply_wan_call_locks(actual, cfg=cfg) == actual


def test_fragment_only_entrance_keeps_scene_and_restores_portrait_for_reveal(tmp_path):
    from jiuwenswarm.server.runtime.designer.pipeline.reference_binding import ReferenceSlot
    from jiuwenswarm.server.runtime.designer.pipeline.wan_call_locks import visible_staging_prompt

    source = {"id": "portrait", "config": {"pipeline": "character", "character_id": "guest"}}
    ctx = SimpleNamespace(graph={"nodes": [source], "metadata": {"director_composed_on_bootstrap": True}})
    slots = [ReferenceSlot(1, "character", "Guest", tmp_path / "guest.png", "portrait"),
             ReferenceSlot(2, "scene", "Porch", tmp_path / "porch.png", "porch")]
    entry = clip(1, "porch")
    line = "Only a mustard sleeve and the cane tip show at the pillar."
    entry["config"]["fragment_only_cast"] = {"guest": line}
    overrides = {"first_frame": None, "reference_images": [str(s.path) for s in slots]}
    kept = continuity._bind_visible_cast(ctx, entry, slots, overrides)
    assert [(s.index, s.role) for s in kept] == [(1, "scene")]
    assert overrides["reference_images"] == [str(slots[1].path)]
    assert line in visible_staging_prompt("Street camera.", entry["config"], clip=True)
    assert continuity._bind_visible_cast(ctx, clip(2, "porch"), slots, {}) == slots
    source["config"]["user_reference_path"] = "uploaded.png"
    assert continuity._bind_visible_cast(ctx, entry, slots, {}) == slots


def test_crowd_anchor_stays_in_scene_and_respects_exit_return_and_crop():
    nodes = [clip(i, scene) for i, scene in enumerate(("hall", "yard", "hall", "hall", "hall", "hall"), 1)]
    ctx = SimpleNamespace(graph={"nodes": nodes})
    for node in nodes:
        node["config"]["crowd_lock"] = {"present": True}
    assert continuity._crowd_reference_source(ctx, nodes[-1]) == "shot1"
    nodes[2]["config"]["crowd_lock"] = {"disposition": "exited"}
    nodes[3]["config"]["crowd_lock"] = {"disposition": "returned"}
    assert continuity._crowd_reference_source(ctx, nodes[3]) is None
    assert continuity._crowd_reference_source(ctx, nodes[-1]) == "shot4"
    nodes[-1]["config"]["crowd_lock"] = {"disposition": "off_camera"}
    assert continuity._crowd_reference_source(ctx, nodes[-1]) is None


@pytest.mark.asyncio
async def test_crowd_image_binds_at_end_and_never_displaces_a_reference(tmp_path, monkeypatch):
    from jiuwenswarm.server.runtime.designer.handlers import common
    from jiuwenswarm.server.runtime.designer.pipeline import model_capacity
    from jiuwenswarm.server.runtime.designer.pipeline.reference_binding import ReferenceSlot
    nodes = [clip(1, "room"), clip(2, "room")]
    ctx = SimpleNamespace(graph={"nodes": nodes})
    for node in nodes:
        node["config"]["crowd_lock"] = {"present": True}
    slot = ReferenceSlot(1, "character", "Ruth", tmp_path / "ruth.jpg")
    ref = tmp_path / "crowd.jpg"
    monkeypatch.setattr(continuity, "_crowd_still", lambda path, directory, *, at_end: ref)
    monkeypatch.setattr(common, "canvas_output_dir", lambda graph: tmp_path)
    monkeypatch.setattr(common, "node_output_video_paths", lambda ctx, node_id: [tmp_path / (node_id + ".mp4")])
    capacity = SimpleNamespace(supports_reference_images=True, max_reference_images=2)
    monkeypatch.setattr(model_capacity, "active_video_capacity", lambda: capacity)
    overrides, slots = {"reference_images": [str(slot.path)]}, [slot]
    await continuity._add_crowd_reference(ctx, nodes[1], slots, overrides)
    assert overrides["reference_images"] == [str(slot.path), str(ref)]
    assert slots[0] == slot and slots[1].node_id == "shot1"
    await continuity._add_crowd_reference(ctx, nodes[1], slots, overrides)
    assert len(slots) == 2


def test_reserved_floor_is_preserved_at_image_and_video_calls_but_real_wheelchair_and_speech_survive():
    from jiuwenswarm.server.runtime.designer.pipeline.wan_call_locks import apply_image_call_locks, apply_wan_call_locks

    draft = 'One empty wheelchair space by the chair. An empty wheelchair stands in the corridor.'
    for fn, cfg in [(apply_image_call_locks, {"is_scene_master": True}), (apply_wan_call_locks, {})]:
        sent = fn(draft, cfg=cfg)
        assert "unobstructed floor space" in sent and "empty wheelchair stands" in sent
        assert fn(draft, cfg={**cfg, "user_edit_prompt": draft}) == draft
    quote = "I requested an empty wheelchair space."
    actual = apply_wan_call_locks(draft + " " + quote, cfg={"speech_line": quote})
    assert quote in actual and actual.count("unobstructed floor space") == 1
    old = "Floor kept empty for a wheelchair. Clock and wheelchair space stay fixed; wheelchair space empty."
    sent = apply_wan_call_locks(old, cfg={})
    assert "wheelchair" not in sent and "Clock" in sent
    assert "a wheelchair" in apply_wan_call_locks("Jo approaches in a wheelchair.", cfg={})


def test_scene_and_shot_visual_constraints_reach_the_generated_graph():
    from jiuwenswarm.server.runtime.designer.script_analysis import _normalize_llm_analysis
    from jiuwenswarm.server.runtime.designer.smart_graph import build_smart_video_graph

    source = {"characters": [{"id": "jo", "name": "Jo", "description": "adult"}],
              "scenes": [{"id": "hall", "name": "Shelter Lobby", "visible_constraints": "Bare floor by the chair."}],
              "clips": [{"action": "Jo accepts the tray", "on_screen": ["jo"], "setting_id": "hall",
                         "visible_constraints": "One green tray ends in Jo's hands."}]}
    analysis = _normalize_llm_analysis(source, {"user_prompt": "Jo accepts the tray."})
    graph = build_smart_video_graph(project_id="test", prompt="Jo accepts the tray.", analysis=analysis)
    by_id = {n["id"]: n["config"] for n in graph["nodes"]}
    assert by_id["n_scene_1"]["visible_constraints"] == "Bare floor by the chair."
    assert by_id["n_clip_1"]["visible_constraints"].splitlines() == [
        "Bare floor by the chair.", "One green tray ends in Jo's hands.",
    ]


def test_cut_review_cannot_hide_a_failed_or_unchecked_requirement():
    import json
    checks = {name: {"verdict": "pass", "evidence": "Visible at the final frame."}
              for name in continuity._CUT_CHECKS}
    assert continuity._cut_assessment(json.dumps({"checks": checks}))["review_status"] == "passed"
    del checks["occlusion"]
    assert continuity._cut_assessment(json.dumps({"checks": checks}))["review_status"] == "unverified"
    checks["empty_or_occupied_space"] = {"verdict": "fail", "evidence": "Wheelchair beside chair at midpoint."}
    result = continuity._cut_assessment(json.dumps({"checks": checks}))
    assert result["review_status"] == "issues_found" and "Wheelchair" in result["observations"]
    assert continuity._cut_assessment("no visible failure")["review_status"] == "unverified"


def test_explicit_one_clip_per_numbered_beat_excludes_setup_prose():
    from jiuwenswarm.server.runtime.designer.pipeline.director_contract import _explicit_clip_count_from_prompt
    words = "One six-second clip for each numbered beat. Establish the classroom. (1) Ask. (2) Listen."
    assert _explicit_clip_count_from_prompt(words) == 2
    assert _explicit_clip_count_from_prompt(words.replace("(2)", "(4)")) == 0
    assert _explicit_clip_count_from_prompt("Show two props (1) and (2).") == 0


def test_authored_numbered_handoff_reaches_the_clip_when_the_planner_invents_a_second_box():
    from jiuwenswarm.server.runtime.designer.script_analysis import _normalize_llm_analysis
    from jiuwenswarm.server.runtime.designer.smart_graph import build_smart_video_graph
    prompt = "One clip per numbered beat. (1) Jo stacks boxes. (2) Jo hands them a box."
    source = {"characters": [{"id": "jo", "name": "Jo", "description": "Adult volunteer"}],
              "scenes": [{"id": "pantry", "name": "Church Pantry"}],
              "clips": [{"action": action, "setting_id": "pantry", "on_screen": ["jo"]} for action in
                        ["Jo stacks boxes.", "Jo hands one helper a box and then gets another box."]]}
    analysis = _normalize_llm_analysis(source, {"user_prompt": prompt})
    graph = build_smart_video_graph(project_id="test", prompt=prompt, analysis=analysis)
    cfg = next(n["config"] for n in graph["nodes"] if n["id"] == "n_clip_2")
    assert cfg["clip_action"] == cfg["user_beat"] == "Jo hands them a box."


@pytest.mark.parametrize("setup,count", [
    ("Make exactly six six-second clips", 6),
    ("Exactly seven six-second clips across three intercut settings", 7),
    ("Exactly 3 shots", 3),
])
def test_numbered_script_with_matching_explicit_clip_count(setup, count):
    from jiuwenswarm.server.runtime.designer.pipeline.director_contract import numbered_clip_beats

    actions = [f"Action {i}." for i in range(1, count + 1)]
    script = setup + " " + " ".join(f"({i}) {beat}" for i, beat in enumerate(actions, 1))
    assert numbered_clip_beats(script) == actions
    assert not numbered_clip_beats(script.replace("(2)", "(8)"))
    assert not numbered_clip_beats(setup + " (1) lighting (2) sound")
    assert not numbered_clip_beats("Lighting options: (1) bright (2) soft")


@pytest.mark.asyncio
async def test_checked_view_replaces_inconsistent_draft_without_reappending_it(monkeypatch):
    from jiuwenswarm.server.runtime.designer.pipeline.wan_call_locks import apply_wan_call_locks

    graph = {"metadata": {"director_composed_on_bootstrap": True}}
    cfg = {"user_beat": "Walk inside.", "visible_constraints": "The far hatch frames the lens."}
    model = AsyncMock(return_value="VIEW=BR\nFrom the lobby, she crosses the threshold into the room.")
    monkeypatch.setattr(continuity, "continuity_vision", model)
    fixed = await continuity._check_shot_staging(SimpleNamespace(graph=graph), cfg, "Walk out.",
                                                 ["predecessor", "location"], True)
    assert model.await_args.args[-1] == ["predecessor", "location"]
    assert cfg["user_beat"] in model.await_args.args[-2]
    header, body = fixed.splitlines()
    assert header == "VIEW=BR"
    sent = apply_wan_call_locks("Walk out.", scene_staging=body, cfg=cfg, graph=graph)
    assert body in sent and cfg["user_beat"] in sent
    assert "far hatch" not in sent
    model.return_value = "KEEP"
    assert await continuity._check_shot_staging(None, cfg, "Original.", [], False) == "Original."


def test_visual_pass_requires_frame_evidence_when_scoring_a_new_render():
    import json
    checks = {key: {"verdict": "pass", "evidence": "Visible.", "frames": [2, 11]}
              for key in continuity._CUT_CHECKS}
    assert continuity._cut_assessment(json.dumps({"checks": checks}), require_frames=True)["review_status"] == "passed"
    checks["occlusion"]["frames"] = [False, 17]
    result = continuity._cut_assessment(json.dumps({"checks": checks}), require_frames=True)
    assert result["review_status"] == "unverified"
    assert result["checks"]["occlusion"]["verdict"] == "uncertain"


@pytest.mark.asyncio
async def test_directed_single_scene_shot_gets_its_own_visual_receipt(tmp_path, monkeypatch):
    node = clip(1, "dining")
    graph = {"nodes": [node], "metadata": {"director_composed_on_bootstrap": True}}
    ctx = SimpleNamespace(graph=graph)
    model = AsyncMock(return_value="The guest joins the table.")
    monkeypatch.setattr(continuity, "continuity_vision", model)
    monkeypatch.setattr(continuity, "frame_sheet", lambda _: b"only this location")
    video = tmp_path / "closing.mp4"
    await continuity.review_rendered_cut(ctx, node, video, "Four people at the table.", [])
    receipt = continuity._read_cut_record(video)
    assert receipt["shot"] == node["id"] and receipt["predecessor"] is None
    assert len(model.await_args.args[-1]) == 1
