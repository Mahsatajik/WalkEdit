# Full-body edits with MotionFix

WalkEdit can run the pretrained TMED model on the bundled four-second ACCAD walk. The optional local adapter uses the released text encoder and motion denoiser. It needs no SMPL-X files, SMPL-H files, training dataset, LLM provider or API key. It currently supports only the bundled skeleton. Video uploads still follow the separate reconstruction pipeline.

## Setup

Review the [upstream terms](../THIRD_PARTY.md) before downloading. The authors describe non-commercial scientific research use. Allow about 2.5 GiB for model files in addition to Python and PyTorch.

From the repository root in a virtual environment, run

```bash
python -m pip install -r requirements-tmed.txt
python scripts/prepare_tmed.py
python walkedit_app.py --demo
```

Preparation downloads the [released checkpoint](https://github.com/athn-nik/motionfix#evaluation-of-model), feature statistics and CLIP tokenizer into the ignored directory `data/tmed/`. It verifies pinned SHA-256 digests before loading the original pickle files and extracts inference weights into SafeTensors. If Drive limits automated downloads, put the official `last.ckpt` in that directory and rerun preparation. Do not substitute other pickles or bypass digest checks. Once prepared, only `model.safetensors` and `tokenizer.json` are needed at runtime.

## Try an edit

1. Open http://127.0.0.1:7863. The **MotionFix · Full body** input appears below the walking styles when the prepared files are present.
2. Enter a short English instruction such as **Bend the knees more** and select **Generate with TMED**. This input always runs locally. The equivalent local chat command is `MotionFix: Bend the knees more`. Leave LLM interpretation off when using that command in chat.
3. Compare the tracks. **New variation** increments the seed. **Clear style** removes the generation and keeps timing. **Undo** restores the prior revision. Selecting a walking style replaces the TMED edit and vice versa.

Instructions are limited to 240 characters and 75 CLIP tokens. They are saved locally in the session history and edit plan. Generation always starts from the original clip, then applies the current timing map. Speed intervals do not limit the motion instruction. The model loads on first use and stays in memory. CUDA is selected when available. On CPU, try `OMP_NUM_THREADS=4 python walkedit_app.py --demo` if thread overhead is high.

## Method and limitations

The adapter estimates local rotations from bone directions, interpolates missing landmarks and encodes each frame as 207 standardized features. These include root velocity, tilt, yaw change, 21 joint rotations and 22 local joint positions. It runs 16 spaced reverse steps starting at step 110 of the trained 300-step cosine schedule. The three guidance branches use scales 2 for motion and 4 for text. Each clean estimate blends 72% guided prediction with 28% source to reduce loss of the original gait. This is a WalkEdit sampling configuration, not a reproduction of the paper's evaluation.

The decoder integrates pelvis motion and heading, then projects predicted joint directions onto the original ACCAD bone lengths. No mesh is generated. Bone twist is ambiguous, feet can slide and the trajectory can change. Source contact correction is off by default because footfalls may differ. Enable [Preserve steps with IK](REFINEMENT.md) to retain the original stance schedule. Prompt adherence varies. For example, in a CPU trial with seed 0, the wrists stayed below the head for “raise both arms above the head”. Inspect the actual movement before relying on it.

## Verification

```bash
python -m pip install -r requirements-test.txt
WALKEDIT_TEST_TMED=1 python -m unittest discover -s tests -p test_tmed.py -v
```

The optional checkpoint test checks for finite, distinct tracks from two prompts at the same seed and verifies source bone lengths. It does not score semantic correctness. Regular CI runs the conversion, command, timing and failure tests offline without weights.
