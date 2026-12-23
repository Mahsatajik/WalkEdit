# Generating a walking style

Install the demo dependencies and run the sample workspace.

```bash
python -m pip install -r requirements-demo.txt
python walkedit_app.py --demo
```

Open http://127.0.0.1:7863. In **Walk style**, choose a profile, adjust
**Strength** and select **Generate**. Press **Play** to compare the
original and the result. **New variation** draws a new arm trajectory.
**Undo** restores the previous revision. **Clear style** keeps timing edits.
**Reset** clears both. Download **Joints JSON** for the animated skeleton
and **Edit JSON** for the settings and source-time map.

| Local command | Effect |
| --- | --- |
| `Walk tired` | Lean forward, tip the head down and reduce arm swing |
| `Style confident at 70% seed 9` | Blend a more upright posture and a stronger swing into the walk |
| `Walk energetically` | Increase swing and elbow flexion |
| `Set speed to 1.5x` | Keep the current style and resample the source |
| `New variation` | Increment the seed while keeping strength and timing |

Use one change per message. Strength ranges from 1 to 100 percent.
Style always spans the full clip. A timing interval affects speed only.
The optional [language model](LANGUAGE.md) can propose a style or timing
edit for review. The style controls and local commands work without it.

## Model and constraints

This is a small conditional Gaussian generator for the 22-joint ACCAD
Quick Walk skeleton. It samples arm motion from measured gait statistics.
Torso pitch, neck pitch, swing gain and the target elbow bend are authored
controls. The recording has no emotion labels. The profile names describe
visual intentions, with no claim of emotion recognition or generalization.

At 30 Hz, the horizontal hip axis defines a moving coordinate frame. A
linear model predicts bilateral arm swing and elbow flexion from thigh
directions and derivatives. Seeded Gaussian samples use the fitted residual
covariance. Temporal filtering smooths their trajectories. Each arm is
reconstructed along its chain using the source bone lengths. Style strength
blends bone directions and scales spine rotations. Generation runs on the
source clock before resampling. A final length projection matches the
timing-only skeleton even at fractional samples. The pelvis and lower body
retain the exact timing-only trajectories. Separate foot IK remains a viewer
option. The generator does not check collisions or dynamics.

## Reproducing the fit

Use the [credited ACCAD archive](../THIRD_PARTY.md) from `scripts/demo.py`
at `data/accad-quickwalk.zip`. Run `python -m scripts.fit_gait` from the root
to regenerate `walkedit/gait_stats.json`. This small file contains regression
coefficients and covariance, with no raw BVH frames. The fit excludes the
2–6 second demo and a 0.1-second buffer on either side. Filtering out frames
with horizontal root speed at or below 0.08 m/s leaves 175 frames. Mirroring
the left and right channels balances the training examples. Both segments
come from the same recording, so this is not an independent benchmark.

Run `python -m unittest discover -s tests -v` to check seed reproducibility,
bone and foot preservation, timing composition, input validation and undo.
The implementation currently supports the demo only. It does not generate
arbitrary actions, change step length or write SMPL-X pose parameters.
