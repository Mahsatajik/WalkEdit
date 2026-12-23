<div align="center">

# WalkEdit

**Drag a joint, set keyframes and compare the edited walk in 3D.**

Try the skeleton editor without body models, or reconstruct and retime your own video with SMPL-X.

![Python](https://img.shields.io/badge/Python-3.10%2B-8bbaf5?style=flat-square)
![SMPL-X](https://img.shields.io/badge/Body_model-SMPL--X-6ce5bd?style=flat-square)
![CPU](https://img.shields.io/badge/Inference-CPU_baseline-c5d2e7?style=flat-square)
![Status](https://img.shields.io/badge/Status-Research_prototype-f5cc88?style=flat-square)

[Chat workspace](#chat-workspace) · [Quick start](#quick-start) · [Video fitting](#fit-your-own-video) · [Method](docs/METHOD.md) · [Architecture](docs/ARCHITECTURE.md)

</div>

## Edit a gesture without changing the pace

![Drag the right wrist, set two keyframes and replay the walk at its original speed](docs/assets/joint-editor.gif)

**Watch the right wrist on the green skeleton.** The two gold diamonds mark targets at 1.400 and 2.133 seconds. The arm returns to its original motion by 3.000 seconds. The legs, the walk speed and all frames outside 0.500–3.000 seconds stay unchanged.

```bash
python -m pip install -r requirements-demo.txt
python walkedit_app.py --demo
```

Open [the local editor](http://127.0.0.1:7863), scrub to a frame, drag a wrist or ankle on the right, and choose **Save keys**. [Joint editor guide](docs/KEYFRAMES.md)

| Task | Earlier chat demo | Current workspace |
| --- | --- | --- |
| Change timing | English speed and interval commands on a prepared motion | Same commands plus optional reviewed LLM suggestions |
| Edit a pose | Timing controls only | Drag endpoints, blend poses, generate styles and stabilize steps on the bundled walk |
| Inspect the result | Rendered video | Synchronized 3D views, scrubbing, joint JSON and revision history |
| Start from video | Fit separately before opening chat | Upload and reconstruct in the web app with the required model files |

## Change speed on a reconstructed video

![Original and 1.5x SMPL-X motion from one fixed camera](docs/assets/smplx-comparison.gif)

A **2.00-second** walking clip from KTH is reconstructed as SMPL-X motion and retimed at **1.5× speed**. Both versions render at 30 FPS from the same camera. The edited motion lasts **1.33 seconds**, then holds its final pose while the original finishes.

[Watch the MP4](docs/assets/smplx-comparison.mp4) · [Local interval edit](docs/assets/segment-comparison.mp4)

## Why this project

| Stage | Implementation | Output |
| --- | --- | --- |
| Recover | Video landmarks, confidence-weighted SMPL-X joint fitting, temporal regularization | Pose, orientation, shared body shape, estimated root translation |
| Pose | Endpoint keyframes, two-link IK, region masks and optional MotionFix generation | Editable ACCAD joint tracks |
| Retime | Source-time mapping, linear translation interpolation, quaternion SLERP | A motion with a new duration or locally edited interval |
| Compare | Mesh generation and shared-camera OpenGL rendering | Side-by-side video and fitting diagnostics |

Reconstruction, editing, and rendering run independently through a documented motion format. Swap the reconstruction source or add a time map while reusing the downstream stages. See the [method](docs/METHOD.md) and [experiment plan](docs/RESEARCH.md).

## Chat workspace

[Interactive 3D viewer](docs/VIEWER.md) · Compare original and edited skeletons with a shared orbit camera, frame stepping and a synchronized timeline. With no source configured, try the bundled ACCAD demo.

**Type a timing command. Get a new 3D motion and a rendered comparison.** English commands run locally by default. [Optional language models](docs/LANGUAGE.md) can propose timing changes using llama.cpp or OpenAI. Review each suggestion before rendering.

### Generate walking styles without a body model

Start the [joint editor](#edit-a-gesture-without-changing-the-pace) first.

Open http://127.0.0.1:7863 to edit the ACCAD sample. Try **Walk tired**, **Walk confident** or **Walk energetic**, then select **New variation**. The [gait-conditioned generator](docs/GENERATION.md) samples arm motion and adjusts posture while preserving the original footsteps. To use natural language, follow the [provider setup](docs/LANGUAGE.md#choose-a-provider).

Use [Refine motion](docs/REFINEMENT.md) to isolate a body region, blend a generated edit, direct the hands or reduce stance drift in exported joints. Try **Raise both arms above the head** in local chat.

For full-body text edits, [set up the optional MotionFix TMED checkpoint](docs/MOTIONFIX.md). This runs locally on the bundled walk without SMPL-X. The default demo needs no weights.

![WalkEdit chat workspace](docs/assets/chat-workspace.jpg)

[Watch an actual 1.5x chat render](docs/assets/chat-demo.mp4)

### Reconstruct a clip in the browser

Follow [model setup](#fit-your-own-video) to place the MediaPipe pose landmarker and licensed SMPL-X body model in `data/`. Override the detector path with `WALKEDIT_LANDMARKER` if needed.

```bash
python -m pip install -r requirements-app.txt
python walkedit_app.py
```

Open http://127.0.0.1:7863, choose a local MP4 and select **Reconstruct in 3D**. Use a fixed camera with one full body in view. Clips must be 0.2–10 seconds and at most 50 MiB. The worker samples at 30 FPS, fits the body and renders a 1× comparison. Send a command to change the timing. Reload the page to resume monitoring the same session.

The server removes the uploaded and normalized videos after fitting. Motion files, fit metrics, logs, chat history and rendered previews remain in `outputs/chat/<session>/`. An interrupted server can leave temporary files behind. Run locally with trusted clips only.

### Start with an existing motion

After [fitting a video](#fit-your-own-video) and obtaining the SMPL-X body model:

```bash
python -m pip install -r requirements-app.txt
python walkedit_app.py --motion outputs/original.pt --body-model data/SMPLX_NEUTRAL.npz
```

Open **http://127.0.0.1:7863**. The local demo defaults to `outputs/walk-original.pt` if `--motion` is omitted. The default motion is optional for video uploads. Model files are not bundled.

| Say | Result |
| --- | --- |
| `Set speed to 1.5x` | Absolute 1.5x timing relative to the original motion |
| `Make it 20% slower` | Multiply the current target speed by 0.8 |
| `Set speed to 2x from 0.5 to 1.5 seconds` | Edit that interval of source time |
| `Set speed to 2x from 0.5 to 1.5 seconds with a smooth transition of 0.2 seconds` | Ramp into and out of the interval |
| `Set the whole motion to 0.5x` | Clear the interval and slow the whole motion |
| `Undo` / `Reset` | Restore the previous successful edit / original timing |

Commands preserve the current interval and ramp unless explicitly changed. `Reset` clears both. An x-speed always refers to the original motion, not a chain of resampled files. Percentages change the current requested speed. These semantics are shown in the chat before rendering. Unclear, unsupported, out-of-range, and compound requests ask for clarification without changing the motion.

The workspace accepts trusted local reconstructions up to 30 seconds and speeds from **0.25x to 4x**. Each successful edit writes an immutable MP4, edited `.pt`, and JSON plan with the full output-to-source time map. Undo reuses completed renders where possible. Failed renders preserve the previous successful edit. The shorter motion holds its final pose in the comparison; its encoded duration is reported separately.

OpenGL 3.3 and the fitting dependencies are required for mesh rendering. Processing runs locally in one worker; the server binds to loopback. Session history and renders persist under `outputs/chat/` and are excluded from Git. This is a local research workspace, not an authenticated multi-user service. See [chat behavior and validation](docs/CHAT.md).

## Quick start

Use **Python 3.10+**. The skeleton example runs on CPU with the small dependency set.

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python scripts/demo.py
```

The demo downloads ACCAD **Figure Quick Walk**, crops seconds 2–8, and writes **outputs/demo.mp4**.

```bash
# Edit only seconds 2–4 of the cropped motion.
python scripts/demo.py --speed 1.5 --start 2 --end 4

# Ramp smoothly into and out of the edit.
python scripts/demo.py --speed 1.5 --start 2 --end 4 --transition 0.4

# Reuse the downloaded sample.
python scripts/demo.py --offline
```

The skeleton example uses ACCAD motion capture. The mesh example above is reconstructed from a KTH video. See [data sources and terms](THIRD_PARTY.md).

## Fit your own video

Use a short clip with one fully visible person, a fixed camera, and visible feet.

```bash
python -m pip install -r requirements-fit.txt
```

Download [Pose Landmarker Heavy](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task) into **data/pose_landmarker_heavy.task**. Obtain **SMPLX_NEUTRAL.npz** through the [SMPL-X download page](https://smpl-x.is.tue.mpg.de/download.php) and put it in **data/**.

```bash
python fit_smplx.py walk.mp4 data/pose_landmarker_heavy.task data/SMPLX_NEUTRAL.npz outputs/original.pt
python retime.py outputs/original.pt outputs/faster.pt --speed 1.5
python render_smplx.py outputs/original.pt outputs/faster.pt data/SMPLX_NEUTRAL.npz outputs/comparison.mp4
```

The fitter writes **outputs/original.metrics.json** with landmark confidence, pixel reprojection RMSE, and pseudo-3D fitting RMSE. These measure agreement with estimated landmarks. A ground-truth 3D benchmark is required to measure reconstruction accuracy. The included KTH example detected 60/60 frames and achieved 3.15-pixel weighted reprojection RMSE in the upscaled 640 × 480 image. [Recorded diagnostics](docs/example-metrics.json).

Rendering requires **OpenGL 3.3**. The full baseline was exercised on Windows with Python 3.12, CPU PyTorch, and software OpenGL. Headless Linux needs an available OpenGL context, for example through Xvfb and Mesa.

## Edit an existing reconstruction

```bash
python retime.py original.pt edited.pt --speed 1.5 --start 0.5 --end 1.5
```

Add **--transition 0.25** for a smooth speed ramp at each interval edge. Smooth ramps reach the requested peak speed and have a longer duration than a hard switch.

Interval boundaries use **source seconds**. The output clock maps through the edited interval and continues along the remaining source motion. Rotation interpolation follows the shortest quaternion path.

The motion format uses **smpl_params_global** with **global_orient**, **body_pose**, **transl**, and **betas**. A missing frame rate defaults to 30 FPS. This matches the body-motion fields of GVHMR demo results. External GVHMR results need their own validation. Rendering uses default hands, face, and expression. See [method and format notes](docs/METHOD.md).

## What works today

- CPU video-to-SMPL-X body fitting with a shared body shape.
- Whole-clip and interval-specific speed changes, with optional smooth transitions.
- Quaternion SLERP and linear root translation resampling.
- Shared-camera mesh and BVH comparison videos.
- Fitting diagnostics and timing regression checks.
- English timing commands, source-interval edits, undo, and downloadable 3D chat results.

Current limitations include monocular depth ambiguity, errors during limb occlusion, a weak-perspective camera approximation, and possible foot sliding or floor penetration. Root depth translation is fixed. Hard edits switch speed abruptly at their boundaries; smooth transitions are available through --transition. Hands, face, free-form conversational reasoning, and new gait generation are not implemented. The chat supports the documented timing commands.

## Explore the code

```text
fit_smplx.py          Video landmarks → SMPL-X parameters + diagnostics
retime.py             Source-time mapping and motion resampling
render_smplx.py       Shared-camera mesh comparison
preview_walk.py       BVH forward kinematics and skeleton preview
scripts/demo.py       Downloadable CPU example
chat_commands.py      English timing command -> validated edit plan
walkedit_app.py       Local chat API, sessions, and rendering jobs
chat_render.py        Trusted SMPL-X retiming and rendering worker
web/                  Chat workspace interface
tests/               Timing and interpolation checks
docs/                Method, research plan, and demo media
```

```bash
python -m unittest discover -s tests -v
```

Read the [contribution guide](CONTRIBUTING.md). Reconstruction changes should report fitting residuals and visual failure cases. Temporal editing changes should report achieved duration and inspect interval boundaries.

## Acknowledgments and terms

Built with [SMPL-X](https://smpl-x.is.tue.mpg.de/), [MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker), [PyTorch](https://pytorch.org/), [SciPy](https://scipy.org/), and [ModernGL](https://moderngl.readthedocs.io/). Demonstrations use [KTH Actions](https://www.csc.kth.se/cvap/actions/) and [ACCAD / The Ohio State University](https://accad.osu.edu/research/motion-lab/mocap-system-and-data).

Original project code is released under the [MIT license](LICENSE). Body models, datasets, pretrained weights, and demonstration media retain their applicable terms. See [THIRD_PARTY.md](THIRD_PARTY.md).
