# WalkEdit architecture

Run commands from the repository root. The existing CLI files are entry points.
Import the modules under `walkedit` in new experiments.

```mermaid
flowchart TD
    UI[Browser] --> API[api.create_app]
    API --> W[workspace.Workspace]
    W --> C[commands.parse_command]
    C --> E[edits.EditPlan]
    W --> S[storage.SessionStore]
    W --> F[reconstruction.reconstruct]
    F --> B[fit_smplx.py worker]
    W --> R[rendering.subprocess_render]
    R --> P[chat_render.py worker]
    P --> M[motion.edit_motion]
    P --> V[render_smplx.py]
    CLI[retime.py] --> M
    M --> T[timing]
    E --> T
    N[Research notebook] --> T
```

## Run a timing experiment

With the base requirements installed, compare clocks without loading PyTorch,
SMPL-X, FastAPI or OpenGL.

```python
from walkedit.timing import source_times

for ramp in (0, 0.2):
    times = source_times(121, 30, 30, 2, start=1, end=3, transition=ramp)
    print(ramp, len(times), len(times) / 30)
```

Each entry is a source timestamp in seconds for one output frame. The final
source sample is at `(frames - 1) / fps`. Playback duration is `frames / fps`.
For a trusted reconstruction, call `edit_motion(source, output, **plan.to_dict())`
with a validated EditPlan. The returned source times are the same ones used for
translation interpolation and joint SLERP. Use them to transfer contact labels
to the edited clock. Future contact correction belongs after resampling and
before mesh generation. Keep the uncorrected output for comparison.

## Extend the workspace

- Pass a local `parser(text, current_plan, source_span)` to `create_app`.
  Return `Command("edit", plan)` or `Command("undo")`. Raise CommandError for
  ambiguous requests. The workspace validates the plan before scheduling it.
  The local parser holds the session lock. Optional model suggestions run
  outside the lock and check session freshness before saving a proposal.
- Pass a synchronous `renderer(source, model, destination, plan_dict)` for a new
  backend. Write comparison.mp4, edited.pt and edit.json in the revision folder.
  Return JSON-compatible metadata including edited_seconds, edited_frames and
  output_fps. Raise on failure to preserve the last successful version.
- SessionStore writes session.json by atomic replacement. Workspace owns
  version history and undo. A new process marks interrupted jobs failed when
  their session is read. Use one process and one render worker per output root.
  Keep inputs immutable for the lifetime of the app.
- The local app invokes the fitting command in a separate process after bounded MP4 decoding. Each upload binds a new session to its own original.pt and the configured body model. Model weights and source videos stay outside Git.

## Verify

Install requirements-test.txt and run `python -m unittest discover -s tests -v`.
The HTTP tests use a fake renderer. A full mesh comparison also requires
the body model, source motion and an OpenGL context described in the README.
