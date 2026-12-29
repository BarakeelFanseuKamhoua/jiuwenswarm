"""Offline storyboard-to-wire tests. Never contact a planner or media provider."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from jiuwenswarm.agents.harness.common.tools import gen_toolkits as gen
from jiuwenswarm.server.runtime.designer import media_generation as media
from jiuwenswarm.server.runtime.designer.previs import motion, planner, render


def shot(index):
    return {"index": index, "camera": [[0, 0, 1.4, 5, 0, 1, 0], [1, index, 1.5, 4, 0, 1, 0]],
            "objects": [{"id": "walker", "kind": "actor", "size": 1,
                         "keys": [[0, -1, 0, 0, 90, 0, 0], [1, 1, 0, 0, 90, 0, 80]]}]}


@pytest.fixture
def graph(monkeypatch, tmp_path):
    monkeypatch.setenv("DESIGNER_3D_RENDERER", str(Path(__file__).resolve()))
    monkeypatch.delenv("DESIGNER_3D_MODEL", raising=False)
    monkeypatch.setattr(planner, "canvas_output_dir", lambda g: tmp_path)
    monkeypatch.setattr(planner, "video_settings", lambda g: SimpleNamespace(aspect_ratio="16:9"))
    monkeypatch.setattr(planner, "clamp_clip_duration", lambda n: int(n))
    monkeypatch.setattr(planner.model_tools, "list_configured_models", lambda: [
        {"id": "other"}, {"model_id": "configured-id", "model_name": "deepseek-chat"}])
    monkeypatch.setattr(planner.model_tools, "call_model_tool", AsyncMock(return_value={
        "ok": True, "text": json.dumps({"shots": [shot(1), shot(2)]})}))

    def fake_render(directory, exe, ffmpeg, plan, durations, ratio):
        assert durations == [4, 5]
        for i in (1, 2):
            (directory / f"shot-{i}.mp4").write_bytes(bytes([i]))
        (directory / "storyboard.mp4").write_bytes(b"preview")

    monkeypatch.setattr(planner, "render", fake_render)
    from jiuwenswarm.server.runtime.designer.handlers import clip

    monkeypatch.setattr(clip, "_find_ffmpeg", lambda: "ffmpeg")
    return {"metadata": {"approved_brief": "brief", "approved_storyboard": "board"},
            "nodes": [{"id": "board", "config": {"pipeline": "storyboard", "planned_shots": [
                {"clip_index": 1, "timeline": "0-4"}, {"clip_index": 2, "timeline": "4-9"}]}},
                      *[{"id": f"n_clip_{i}", "config": {"pipeline": "clip", "clip_index": i}} for i in (2, 1)]]}


@pytest.mark.asyncio
async def test_one_plan_shots_out_of_order_and_stale_inputs(graph):
    await planner.prepare(graph)
    call = planner.model_tools.call_model_tool
    call.assert_awaited_once()
    assert call.await_args.kwargs["preferred_model"] == "configured-id"
    assert json.loads(call.await_args.kwargs["prompt"])["storyboard"] == "board"
    _, second, first = graph["nodes"]
    assert planner.guide_for(graph, second, 5, "16:9").read_bytes() == b"\x02"
    path = planner.guide_for(graph, first, 4, "16:9")
    assert path.read_bytes() == b"\x01"
    assert not planner.guide_for(graph, first, 5, "16:9")
    assert not planner.guide_for(graph, first, 4, "9:16")
    assert not planner.guide_for(graph, {**first, "id": "copy"}, 4, "16:9")
    graph["metadata"]["approved_brief"] += " edit"
    assert not planner.guide_for(graph, second, 5, "16:9")
    graph["metadata"]["approved_brief"] = "brief"
    path.write_bytes(b"replacement")
    assert not planner.guide_for(graph, first, 4, "16:9")
    graph["metadata"]["previs"]["directory"] = "../other"
    assert not planner.guide_for(graph, second, 5, "16:9")


@pytest.mark.asyncio
async def test_opt_in_only_and_no_repair_round(graph, monkeypatch):
    monkeypatch.delenv("DESIGNER_3D_RENDERER")
    await planner.prepare(graph)
    call = planner.model_tools.call_model_tool
    call.assert_not_awaited()
    monkeypatch.setenv("DESIGNER_3D_RENDERER", str(Path(__file__).resolve()))
    call.return_value = {"text": "invalid"}
    await planner.prepare(graph)
    call.assert_awaited_once()
    assert graph["metadata"]["previs"]["status"] == "unavailable"
    assert graph["metadata"]["approved_storyboard"] == "board"


@pytest.mark.parametrize("change", ["duplicate", "nan", "time", "degenerate", "executable", "oversize"])
def test_reject_invalid_tracks(change):
    data = shot(1)
    obj = data["objects"][0]
    if change == "duplicate":
        data["objects"].append(obj)
    if change == "nan":
        obj["keys"][0][1] = float("nan")
    if change == "time":
        obj["keys"][1][0] = .95
    if change == "degenerate":
        data["camera"][0][3] = 0
    if change == "executable":
        obj["keys"][0][1] = "import os"
    if change == "oversize":
        obj["keys"] *= 17
    with pytest.raises(ValueError):
        render.encode_shot(data, (960, 540), 5)


@pytest.mark.asyncio
@pytest.mark.parametrize(("backend", "model"), [
    (gen.MINIMAX, "MiniMax-H3"), (gen.DASHSCOPE, "wan3.0-video"),
    (gen.MODELARK, "doubao-seedance-2-5-260628"), (gen.VLLM_OMNI, "MiniMax-H3"),
    (gen.OPENROUTER, "bytedance/seedance-2.0"),
])
async def test_motion_submission_and_poll(graph, tmp_path, monkeypatch, backend, model):
    await planner.prepare(graph)
    monkeypatch.setenv("DESIGNER_3D_MEDIA_URL", "https://cdn.example/shot")
    monkeypatch.setenv("DESIGNER_3D_MEDIA_ROOT", str(tmp_path))
    target = gen.GenerationTarget(backend, "dummy", "https://ark.cn-beijing.volces.com/api/v3", model)
    monkeypatch.setattr(media, "_target", lambda *args: target)
    monkeypatch.setattr(media, "_VIDEO_POLL_SECONDS", 0)
    refs = ("https://example.org/cast.png", "https://example.org/room.png")
    monkeypatch.setattr(gen, "_dashscope_upload_file", lambda m, p, *args: "oss://" + Path(p).name)
    ok = SimpleNamespace(is_success=True, json=lambda: {"task_id": "job"})
    ark = AsyncMock(return_value=("", ok, {"id": "job"}, None))
    wan = AsyncMock(return_value=("", ok, {"output": {"task_id": "job"}}, None))
    mini = AsyncMock(return_value=ok)
    local = AsyncMock(return_value=gen._pending_submit_message("job", "queued", 0))
    router = AsyncMock(return_value=gen._pending_submit_message("job", "queued", 0))
    poll = AsyncMock(return_value="Video generated successfully!\nSaved to: output.mp4")
    monkeypatch.setattr(gen, "_modelark_post", ark)
    monkeypatch.setattr(gen, "_dashscope_post", wan)
    monkeypatch.setattr(motion.httpx.AsyncClient, "post", mini)
    monkeypatch.setattr(gen, "_openrouter_run_video", router)
    monkeypatch.setattr(gen.vllm_omni_gen, "fetch_served_model_id", lambda *args: model)
    monkeypatch.setattr(gen, "submit_video", local)
    monkeypatch.setattr(gen, "check_video", poll)
    extras = {"capture_request": True} if hasattr(media.DesignerVideoRequest, "capture_request") else {}
    req = media.DesignerVideoRequest("walk", "16:9", "720p", reference_images=refs, **extras,
                                     motion_context=(graph, graph["nodes"][1]))
    result = await media.generate_video(req)
    assert result["video_path"] == "output.mp4"
    if extras:
        receipt = result["submitted_request"]
        assert receipt["prompt"].endswith("walk") and len(receipt["reference_sha256"]) == 2
        assert len(receipt["motion_sha256"]) == 64
        assert all(uri not in json.dumps(receipt) for uri in refs)
    poll.assert_awaited_once_with(target, "job", None)
    if backend == gen.VLLM_OMNI:
        sent = local.await_args.args[1]
        assert sent.reference_image_uris == refs and sent.extra["reference_videos"][0].endswith("shot-2.mp4")
    elif backend == gen.OPENROUTER:
        items = router.await_args.args[3]["input_references"]
        assert items[-1]["video_url"]["url"].endswith("/shot-2.mp4")
        assert [item["image_url"]["url"] for item in items[:-1]] == list(refs)
    elif backend == gen.DASHSCOPE:
        items = wan.await_args.args[-1]["input"]["media"]
        assert items[-1] == {"type": "reference_video", "url": "oss://shot-2.mp4"}
        assert [item["url"] for item in items[:-1]] == list(refs)
    else:
        body = mini.await_args.kwargs["json"] if backend == gen.MINIMAX else ark.await_args.args[-1]
        items = body["content"]
        assert items[-1]["role"] == "reference_video"
        video = items[-1]["video_url"]["url"]
        if backend == gen.MODELARK:
            assert video.startswith("https://cdn.example/shot/") and video.endswith("/shot-2.mp4")
        else:
            assert video == "data:video/mp4;base64,Ag=="
        assert [item["image_url"]["url"] for item in items[1:-1]] == list(refs)


@pytest.mark.asyncio
async def test_no_displacement_or_paid_resubmission(graph, monkeypatch):
    await planner.prepare(graph)
    submit = AsyncMock(return_value="[ERROR]: provider refused")
    monkeypatch.setattr(motion, "_submit", submit)
    monkeypatch.delenv("DESIGNER_3D_MEDIA_URL", raising=False)
    target = gen.GenerationTarget(gen.DASHSCOPE, "", "", "wan3.0-video-prime")
    for changes in ({"first_frame": "photo"}, {"reference_file": "file"}, {"duration": 16},
                    {"prompt": "a"*20000}, {"reference_images": tuple(map(str, range(11)))}):
        req = media.DesignerVideoRequest(**{"prompt": "walk", "resolution": "480p", "aspect_ratio": "16:9",
                                            "motion_context": (graph, graph["nodes"][1]), **changes})
        assert await motion.generate(target, req, req.reference_images, None) is None
    req = media.DesignerVideoRequest("walk", "16:9", "480p", motion_context=(graph, graph["nodes"][1]))
    for backend, model in [(gen.DASHSCOPE, "wan2.6-r2v"), (gen.MODELARK, "seedance-1-5-pro"),
                           (gen.MODELARK, "doubao-seedance-2-0-260128"),
                           (gen.OPENROUTER, "minimax/hailuo-3-max"), (gen.OPENROUTER, "alibaba/wan-3.0")]:
        assert await motion.generate(gen.GenerationTarget(backend, "", "", model), req, (), None) is None
    submit.assert_not_awaited()
    assert "error" in await motion.generate(target, req, (), None)
    submit.assert_awaited_once()


@pytest.mark.skipif(not os.getenv("PREVIS_TEST_BINARY"), reason="set PREVIS_TEST_BINARY to the compiled renderer")
def test_cpp_frame_boundaries(tmp_path):
    import imageio_ffmpeg

    render.render(tmp_path, Path(os.environ["PREVIS_TEST_BINARY"]), imageio_ffmpeg.get_ffmpeg_exe(),
                  {"shots": [shot(1), shot(2)]}, [2, 3], "9:16")
    for name, count in [("shot-1", 48), ("shot-2", 72), ("storyboard", 120)]:
        path = str(tmp_path / f"{name}.mp4")
        assert imageio_ffmpeg.count_frames_and_secs(path)[0] == count
        frames = imageio_ffmpeg.read_frames(path)
        assert next(frames)["fps"] == 24
        assert next(frames) != next(frames)
        frames.close()

@pytest.mark.asyncio
async def test_designer_graph_binding(graph):
    from jiuwenswarm.server.runtime.designer.smart_graph import build_smart_video_graph

    rows = graph["nodes"][0]["config"]["planned_shots"]
    for row in rows:
        row.update(action="Walker crosses the plaza", characters=["Walker"], setting_id="set_1")
    analysis = {"clips": rows, "target_clip_count": len(rows),
                "characters": [{"id": "cast_1", "name": "Walker"}],
                "scenes": [{"id": "set_1", "name": "Plaza"}]}
    project = build_smart_video_graph(project_id="example", prompt="walk", analysis=analysis)
    project["metadata"].update(graph["metadata"])
    await planner.prepare(project)
    assert project["metadata"]["previs"]["status"] == "ready"
    second = next(n for n in project["nodes"] if n["id"] == "n_clip_2")
    assert planner.guide_for(project, second, 5, "16:9").name == "shot-2.mp4"
