"""Designer-only motion adapters. A reference video is never an opening frame or a document."""

import asyncio
import base64
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx

from jiuwenswarm.agents.harness.common.tools import gen_toolkits as gen
from jiuwenswarm.server.runtime.designer.previs.planner import guide_for

logger = logging.getLogger(__name__)
CUE = "Use Video 1 only for movement, timing and camera. Use stills and text for appearance. "


@dataclass(frozen=True)
class Route:
    min_seconds: int
    max_seconds: int
    images: int
    prompt_limit: int


def route(backend: str, model: str) -> Route | None:
    """Conservative intersection of the model and transport, for equal-length guides."""
    name = model.lower()
    if backend == gen.DASHSCOPE and name in {"wan3.0-video", "wan3.0-video-prime"}:
        return Route(2, 15, 10, 20000)
    if backend == gen.MODELARK:
        family = name.removeprefix("doubao-").removeprefix("dreamina-").replace(".", "-")
        if family.startswith(("seedance-2-5-", "seedance-2-6-")) or family in {"seedance-2-5", "seedance-2-6"}:
            return Route(4, 30, 10 if "flash" in family else 30, 10000)
        if family.startswith("seedance-2-0-") or family == "seedance-2-0":
            return Route(4, 15, 9, 5000)
    if backend in (gen.MINIMAX, gen.VLLM_OMNI):
        h3 = name.rsplit("/", 1)[-1]
        if h3 in {"minimax-h3", "minimax-h3-highspeed", "minimax-h3-lite", "minimax-h3-max"}:
            return Route(5 if h3.endswith("-max") else 4, 15, 9, 7000)
    if backend == gen.OPENROUTER:
        if name in {"alibaba/wan-3.0", "alibaba/wan-3.0-prime"}:
            return Route(2, 15, 10, 20000)
        if name in {"bytedance/seedance-2.0", "bytedance/seedance-2.0-fast", "bytedance/seedance-2.0-mini",
                    "bytedance/seedance-2.5", "bytedance/seedance-2.5-flash", "bytedance/seedance-2.6",
                    "bytedance/seedance-2.6-flash", "minimax/hailuo-3"}:
            return Route(5, 15, 9, 5000)
    return None


def _hosted_url(path: Path) -> str | None:
    """Seedance and OpenRouter require hosted videos. Only use an operator's existing media mount."""
    base = os.getenv("DESIGNER_3D_MEDIA_URL", "").rstrip("/")
    root = os.getenv("DESIGNER_3D_MEDIA_ROOT", "")
    parsed = urlsplit(base)
    if (not root or parsed.scheme != "https" or not parsed.hostname or parsed.username or
            parsed.password or parsed.query or parsed.fragment or not Path(root).is_absolute()):
        return None
    mount = Path(root).resolve()
    if not path.is_relative_to(mount):
        return None
    return base + "/" + quote(path.relative_to(mount).as_posix())


def _body(target, req, refs, video: str) -> dict:
    prompt = CUE + req.prompt
    if target.backend == gen.DASHSCOPE:
        media = [{"type": "reference_image", "url": uri} for uri in refs]
        media.append({"type": "reference_video", "url": video})
        return {"model": target.model, "input": {"prompt": prompt, "media": media},
                "parameters": {"resolution": req.resolution.upper(), "ratio": req.aspect_ratio,
                               "duration": req.duration, "audio": bool(req.audio)}}
    if target.backend == gen.OPENROUTER:
        body = gen._openrouter_video_body(target.model, gen.VideoRequest(
            prompt=prompt, aspect_ratio=req.aspect_ratio, resolution=req.resolution,
            duration_seconds=req.duration, generate_audio=req.audio, reference_image_uris=refs,
        ))
        body.setdefault("input_references", []).append({"type": "video_url", "video_url": {"url": video}})
        return body
    content = gen._video_content(prompt, None, list(refs))
    content.append({"type": "video_url", "video_url": {"url": video}, "role": "reference_video"})
    body = {"model": target.model, "content": content, "ratio": req.aspect_ratio, "duration": req.duration}
    if target.backend == gen.MODELARK:
        body.update(resolution=req.resolution.lower(), generate_audio=bool(req.audio), watermark=False)
    else:
        body.update(resolution=gen._minimax_video_resolution(req.resolution, target.model))
    return body


async def _submit(target, req, refs, path: Path, save_dir, transport: dict) -> str:
    headers = {"Authorization": f"Bearer {target.api_key}"}
    if target.backend == gen.VLLM_OMNI:
        served = await asyncio.to_thread(gen.vllm_omni_gen.fetch_served_model_id, target.api_base, target.api_key)
        if not served or served.lower().split("/")[-1] != target.model.lower().split("/")[-1]:
            return "[ERROR]: The served model does not match the selected motion model."
        request = gen.VideoRequest(
            prompt=CUE + req.prompt, aspect_ratio=req.aspect_ratio, resolution=req.resolution,
            duration_seconds=req.duration, reference_image_uris=refs, generate_audio=req.audio,
            extra={"reference_videos": [str(path)]},
        )
        return await gen.submit_video(target, request, save_dir)
    if target.backend == gen.DASHSCOPE:
        bases = gen._dashscope_candidate_bases(target.api_base)
        video = await asyncio.to_thread(gen._dashscope_upload_file, target.model, str(path), target.api_key, bases[0])
        headers.update({"X-DashScope-Async": "enable", "X-DashScope-OssResourceResolve": "enable"})
    elif target.backend in (gen.OPENROUTER, gen.MODELARK):
        video = _hosted_url(path)
        if not video:
            raise ValueError("Missing media mount")
    else:
        video = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    body = _body(target, req, refs, video)
    payload = json.dumps(body, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    if len(payload) > 64 * 1024 * 1024:
        return "[ERROR]: Combined reference request exceeds 64 MiB."
    transport["sha256"] = hashlib.sha256(payload).hexdigest()
    async with httpx.AsyncClient(timeout=60, verify=gen.get_requests_verify()) as client:
        if target.backend == gen.OPENROUTER:
            return await gen._openrouter_run_video(client, target.api_base.rstrip("/"), headers, body, save_dir)
        if target.backend == gen.DASHSCOPE:
            _, resp, data, error = await gen._dashscope_post(
                client, bases, "/services/aigc/video-generation/video-synthesis", headers, body,
            )
            task_id = ((data or {}).get("output") or {}).get("task_id")
        elif target.backend == gen.MODELARK:
            _, resp, data, error = await gen._modelark_post(
                client, gen.normalize_ark_api_base(target.api_base), "/contents/generations/tasks", headers, body,
            )
            task_id = (data or {}).get("id")
        else:
            root = gen._minimax_candidate_roots(target.api_base)[0]
            resp = await client.post(f"{root}/v2/video_generation", headers=headers, json=body)
            data = resp.json()
            error = gen._minimax_base_error(data)
            task_id = data.get("task_id") or (data.get("task") or {}).get("id")
        if error or not task_id or resp is None or not resp.is_success:
            status = resp.status_code if resp is not None else "no response"
            return f"[ERROR]: {target.backend} rejected the motion request ({status})."
        return gen._pending_submit_message(str(task_id), "queued", 0)


async def generate(target, req, refs, save_dir) -> dict | None:
    """Return None only before submission, so provider failures cannot cause duplicate charges."""
    from jiuwenswarm.server.runtime.designer import media_generation as media

    cap = route(target.backend, target.model)
    if not cap or req.first_frame or req.reference_file:
        logger.info("Keeping ordinary clip request for %s with the original media roles", target.model)
        return None
    if len(refs) != len(req.reference_images):
        return {"error": "[ERROR]: Missing or duplicate shot references would change image numbering."}
    if (not cap.min_seconds <= req.duration <= cap.max_seconds or len(refs) > cap.images or
            len((CUE + req.prompt).encode("utf-16-le")) // 2 > cap.prompt_limit):
        logger.warning("Motion guide exceeds the selected route budget, preserving the authored request")
        return None
    path = guide_for(*req.motion_context, req.duration, req.aspect_ratio)
    if not path or (target.backend in (gen.OPENROUTER, gen.MODELARK) and not _hosted_url(path)):
        logger.info("No eligible guide or HTTPS media mount for %s", target.model)
        return None
    # Apply the ordinary still/text contract too when Designer supplies one.
    submission = getattr(media, "video_submission", None)
    if submission and target.backend != gen.VLLM_OMNI:
        ordinary = submission.VideoRequest(
            prompt=CUE + req.prompt, aspect_ratio=req.aspect_ratio, resolution=req.resolution.lower(),
            duration_seconds=req.duration, generate_audio=req.audio, reference_image_uris=refs,
            reference_mode=req.reference_mode, storyboard_shot=True,
        )
        if submission.video_request_problem(target, ordinary):
            return None
    logger.info("Attaching storyboard motion guide %s to %s", path.name, target.model)
    transport = {}
    try:
        result = await _submit(target, req, refs, path, save_dir, transport)
        deadline = time.monotonic() + media._video_timeout_seconds(target.backend)
        while result.startswith("Video job "):
            job, _, status = result[10:].partition(" ")
            if not job or not status.startswith(("submitted and still ", "is still ")):
                break
            if time.monotonic() >= deadline:
                return {"error": f"[ERROR]: Motion job {job} timed out."}
            await asyncio.sleep(media._VIDEO_POLL_SECONDS)
            result = await gen.check_video(target, job, save_dir)
    except Exception as exc:
        return {"error": f"[ERROR]: {target.backend} motion request failed ({type(exc).__name__})."}
    saved = None if result.startswith("[ERROR]") else media._saved_path(result)
    if not saved:
        return {"error": result}
    output = {"video_path": saved}
    if getattr(req, "capture_request", False):
        # Optional delivery contract installed alongside Designer request capture.
        from jiuwenswarm.server.runtime.designer.pipeline.delivery_duration import fit_shot_duration

        delivered, timing = await asyncio.to_thread(fit_shot_duration, Path(saved), req.duration, "")
        output["video_path"] = str(delivered)
        output["submitted_request"] = {
            "backend": target.backend, "model": target.model, "prompt": CUE + req.prompt,
            "duration": req.duration, "ratio": req.aspect_ratio, "resolution": req.resolution.lower(),
            "generate_audio": req.audio, "reference_mode": True, "first_frame_sha256": None,
            "reference_sha256": [hashlib.sha256(uri.encode()).hexdigest() for uri in refs],
            "motion_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "endpoint_id": hashlib.sha256(target.api_base.rstrip("/").encode()).hexdigest(),
            "transport": transport, "delivery_timing": timing,
        }
    return output
