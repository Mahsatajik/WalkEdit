# Joint editor

Use the [editable ACCAD demo](../README.md#edit-a-gesture-without-changing-the-pace) in a WebGL 2 browser. The four rings on the right skeleton are the wrists and ankles. The separate video reconstruction pipeline does not accept joint keys.

## Reproduce the README edit

1. Set **In** to 0.5 and **Out** to 3. These fields use seconds on the original 30 FPS walk. Scrub to 1.400 s and select **Right wrist**.
2. Drag the ring up and to the right. For the recorded pose set the X, Y and Z offsets to 36, 52 and 23 cm. Dragging or changing a slider creates or updates a key. **Add key** pins the current offset without dragging.
3. At 2.133 s set X and Z to 0 and Y to 80. Select **Save keys** and press **Play**. Both walks take four seconds. Only the right elbow and wrist diverge, then rejoin the original track.
4. Choose a joint to see its diamonds. Select a diamond to jump to the nearest output frame, then **Remove key** to delete it. **Clear all** removes keys across all joints. **Discard** reverts the draft. **Undo** restores the previous saved revision.
5. Download **Joints JSON** for the saved result and **Edit JSON** for the plan. Drafts are local to the page. A stale revision must be reloaded before saving.

Drag the background to orbit. Ring drags follow the camera plane. The sliders address world axes in centimetres (Y up, ±100 cm per axis). The solver limits unreachable targets, preserving both segment lengths. Ankles carry their toes rigidly. It does not enforce joint-angle limits, prevent collisions or guarantee ground clearance.

## Timeline and composition

The interval is shared across the four joints. Keys are per joint and use source time, so a speed edit moves their playback times. Different keys can share a timestamp. At an interior interval boundary the offset is zero. At the start or end of the entire clip an explicit key can override zero. Offsets interpolate with cubic smoothstep between anchors. A fast retime may skip a timestamp, and the shorter motion holds its last frame.

Keys apply after timing, generation and refinement. Each offset is relative to that frame's unkeyed endpoint. The optional `before_keys` track preserves this baseline for subsequent edits without accumulating offsets. Manual ankle keys and **Preserve steps with IK** cannot be active together. The separate contact preview is disabled for keyed tracks.

To replace a layer, POST to `/api/sessions/{session}/keyframes` with the current revision and a layer containing at most 128 rows. Each row is an ACCAD joint index (9 left wrist, 13 right wrist, 20 left ankle, 16 right ankle), source milliseconds and three integer offsets in cm. Use `null` for the layer to clear it.

```json
{
  "revision": "0123456789abcdef0123456789abcdef",
  "layer": {
    "start": 500,
    "end": 3000,
    "keys": [[13, 1400, 36, 52, 23], [13, 2133, 0, 80, 0]]
  }
}
```

The README screen recording uses the shared orbit camera and sampled playback frames from Figure Quick Walk by [ACCAD / The Ohio State University](https://accad.osu.edu/research/motion-lab/mocap-system-and-data), cropped and edited under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
