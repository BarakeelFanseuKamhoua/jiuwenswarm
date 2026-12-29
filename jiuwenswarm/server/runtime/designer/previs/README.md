# 3D storyboard motion guides

This optional Designer feature turns a completed Director storyboard into a silent blocking reel and individual MP4 motion references. The renderer draws articulated mannequins and spherical props in a perspective scene with depth occlusion, moving cameras and a metre grid. It does not solve contacts, infer cloth, simulate collisions or guarantee that a generator follows the guide. Model output can borrow unintended visual features from the guide.

## Setup

Build the trusted executable locally from the repository root. Use C++17 and a compiler such as GCC, Clang, MSVC or Zig. Here is a PowerShell example.

```powershell
$src = 'jiuwenswarm/server/runtime/designer/previs/renderer.cpp'
$bin = Join-Path $env:TEMP 'designer-previs.exe'
zig c++ -std=c++17 -O2 $src -o $bin
$env:DESIGNER_3D_RENDERER = $bin
$env:DESIGNER_3D_MODEL = 'deepseek-chat'
```

On Linux or macOS use `c++ -std=c++17 -O2 jiuwenswarm/server/runtime/designer/previs/renderer.cpp -o /tmp/designer-previs` and export the two variables with the corresponding absolute path and model ID. Use a protected executable location for shared installations. FFmpeg with libx264 must be on PATH or available via the application's imageio-ffmpeg installation. Wan uses the existing DashScope SDK upload helper.

Register a DeepSeek chat model in Designer Settings. Set `DESIGNER_3D_MODEL` to its configured model ID, alias or model name. If omitted, the first configured DeepSeek model is used. Start Designer with the environment above. Unset `DESIGNER_3D_RENDERER` and restart to disable both planning and submission. Enabling the feature sends the approved brief and storyboard to the configured planner and can increase both chat and video charges. Wan counts video input time toward usage.

## Using a new project

1. In Design mode, choose the image and video providers and output format. Request a complete film. Give each shot a duration, screen direction, camera and start and end positions. Identify who touches each prop and when. Describe any cropped or offscreen bodies explicitly.
2. The Director finishes the brief, storyboard and graph. One planning step asks DeepSeek for numeric tracks. It does not ask for a second creative review. The normal chat client still applies its own error handling. No model-generated code is executed.
3. In the canvas output directory, inspect `previs-<random>/storyboard.mp4`, `blocking.json`, `shots.txt` and `shot-1.mp4` onwards. The directory is recorded in `metadata.previs`. Clips are split before encoding, then concatenated without re-encoding. Each file is silent H.264 at 24 fps. Its aspect ratio follows the canvas. The guide size is independent of billable output resolution.
4. Designer resolves each shot by index and node ID at video submission. It checks the source digest, aspect ratio, duration and guide hash. Only that shot's guide is eligible. No generated clip is used to create another guide. Existing user-supplied media and opening frames have priority. The feature never discards images to fit an extra video. A rejected submission returns an error without a second paid attempt.
5. A changed brief, storyboard or duration requires a fresh Director plan. An unavailable planner, invalid plan, unsupported route or missing HTTPS mount leaves ordinary generation in place. Check `metadata.previs.status` for `ready` or `unavailable` and search the Designer log for `Attaching storyboard motion guide` to distinguish a rendered guide from a submitted one. A ready guide does not prove provider acceptance.

## Provider routing

| Provider | Eligible models | Guide delivery |
| --- | --- | --- |
| [DashScope](https://www.alibabacloud.com/help/en/model-studio/wan3-video-generation-api-reference/) | Wan 3.0 Video and Prime | Temporary OSS upload, then a reference_video item in input.media after stills. Equal input and output durations from 2 to 15 seconds fit the 30-second total. |
| [ModelArk](https://docs.byteplus.com/en/docs/modelark/video-generation-tutorial) | Doubao / Dreamina Seedance 2.0, 2.5, 2.6 series | HTTPS video_url with role reference_video. Route limits are 4–15 s for 2.0 and up to 30 s for newer variants, subject to the Designer catalog. A deployment alias alone cannot identify a model. |
| [MiniMax native](https://platform.minimax.io/docs/api-reference/video-generation-v2-create) | MiniMax-H3, Highspeed, Lite, Max | Inline MP4 video_url with role reference_video. Use 4–15 s, at least 5 s for Max. Some Designer versions restrict stills on Max. |
| vLLM-Omni | Matching H3 deployment with multimodal video enabled | Local reference_videos multipart input. An incompatible deployment can reject the job. |
| [OpenRouter](https://openrouter.ai/docs/api_reference/videos) | Allowlisted Wan 3.0 / Prime, Seedance 2.x variants and Hailuo 3 | HTTPS input_references. The adapter uses conservative duration and image limits. Check the [current model catalog](https://openrouter.ai/api/v1/videos/models) before changing the allowlist. |

ModelArk and OpenRouter require an operator-managed HTTPS mount. Set `DESIGNER_3D_MEDIA_ROOT` to its absolute local root and `DESIGNER_3D_MEDIA_URL` to the corresponding HTTPS base. The guide must be beneath that root. Designer sends the encoded relative path appended to the base. It never starts a web server or publishes files itself. Configure the server to serve only the random per-project shot MP4 paths for the necessary time. Keep directory listings, prompts, plans, other project files and credentials private. Without a mount those routes continue with the original request.

[Wan 2.6](https://www.alibabacloud.com/help/en/model-studio/wan2-6-r2v) and [2.7 R2V](https://www.alibabacloud.com/help/en/model-studio/wan-video-to-video-api-reference) accept subject video. Automatically introducing mannequin subjects can alter identity. These routes, image-only modes, editing and extension endpoints, and unknown models receive no synthetic video. This feature adds no new model registrations to shared settings.

## Planner and renderer contract

The system prompt in `planner.py` defines the JSON schema and coordinate conventions. Use one-based sequential shots, stable IDs, up to 32 objects per shot and 2–32 linear keys per track from 0 through 1. The current planning budget is 32 shots, 300 seconds total and 8192 requested output tokens. Complicated plans may hit the token limit sooner. The renderer uses Y up, +Z toward the default viewer and degrees for yaw and arm elevation. Camera tracks specify eye and target. Object tracks specify feet or prop centre, yaw and two arm angles. All angles and coordinates must be finite. Keyframe the hand and the prop together for transfers. A clipped arm should be staged with the rest of its actor outside the shot.

`render.encode_shot` converts each validated shot to whitespace-delimited numbers. The header contains width, height, frame count and object count. A camera track follows, then one signed palette ID and scale per object followed by its track. Negative IDs represent props. Each track begins with a count and contains seven numbers per key. The executable emits raw RGB24 on stdout. Python pipes it directly into FFmpeg.

## Offline verification

Set `PREVIS_TEST_BINARY` to the built executable and run `python -m pytest tests/unit_tests/design/test_previs.py -q` in the project environment. Without that variable the compiled-renderer test skips. The tests mock chat and provider transport, exercise the Designer graph and check actual frame counts. They cannot establish visual fidelity, account entitlements or live API acceptance.
