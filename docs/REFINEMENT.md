# Motion refinement and control

Start the [ACCAD demo](../README.md#generate-walking-styles-without-a-body-model) and open **Refine motion**. Choose **Both arms**, **Overhead**, and **100%**, then **Apply refinement**. This works on the original walk, a generated style or a [MotionFix edit](MOTIONFIX.md). Only MotionFix needs weights. The controls are specific to the bundled skeleton and unavailable for reconstructed uploads.

![Original and edited Quick Walk with both hands overhead](assets/refinement.png)

The comparison shows Figure Quick Walk by [ACCAD / The Ohio State University](https://accad.osu.edu/research/motion-lab/mocap-system-and-data), cropped and edited under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Both views share an orbit camera at 30 FPS. Positions are in metres with Y up.

## Controls

- **Region** selects which generated motion to keep. Full body includes root motion. Upper body and legs keep the original pelvis path. Arm selections change only the selected elbows and wrists. Other joints follow the retimed source.
- **Hands** sets an explicit pose for the selected arms throughout the clip. Overhead and forward use two bone directions with a slight elbow bend. Unconstrained keeps the generator's directions. Select a target or generate a variation first to see changes on the original walk.
- **Edit mix** rotates each selected bone through a fraction of the source-to-target angle, retaining the retimed bone length. Root motion blends linearly. Use 100% to reach a pose fully.
- **Smooth changes** filters generated offsets before posing with a Gaussian of 1.25 output frames. The original gait remains unfiltered.
- **Preserve steps with IK** is available for legs and full body. It fixes the source pelvis and hips, detects stance at the original rate and maps contacts through the speed edit. It compares independent leg IK with and without matching the measured leg at contact, easing back to generated motion over 100 ms. The lowest mean horizontal toe speed during stance wins, keeping the input if no candidate improves it. The comparison uses the same fixed pelvis for both measurements. No sustained stance means no foot correction.

Settings persist across speed edits, style changes and new variations until **Clear** removes refinement or **Reset** restores the original. **Undo** restores the preceding revision. Speed intervals affect timing only. The edited joints in the exported JSON include the correction. The optional viewer-only foot comparison is hidden for baked foot corrections.

## Local commands

With LLM interpretation off, try these commands separately.

```text
Raise both arms above the head
Refine left 70% forward
Refine full 100% overhead smooth plant
Clear refinement
```

The general form is `Refine REGION MIX% REACH [smooth] [plant]`. Regions are `full`, `upper`, `arms`, `left`, `right` and `legs`. Reach is `free`, `overhead` or `forward`. Legs require `free`. The form buttons always run locally.

## Reproduction and limits

On the bundled 120-frame clip at 1×, run `MotionFix: raise both arms above the head` with seed 0, then `Refine full 100% overhead smooth plant`. In a CPU run both wrists were above the head in 0 frames before and 120 after applying the explicit pose. Mean stance toe drift fell from 27.26 to 2.28 cm/s across 104 valid foot-frame intervals. These are measurements on one clip. Explicit poses override the model and do not improve its text understanding. Foot locking assumes the original contact schedule, so leave it off for new footwork. There is no collision solver or guarantee of perfect ground contact.

Run the offline checks with `python -m unittest discover -s tests -p test_refinement.py -v`. Set `WALKEDIT_TEST_TMED=1` after preparing the weights to include the real checkpoint.
