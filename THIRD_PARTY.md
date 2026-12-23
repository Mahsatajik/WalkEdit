# Third-party resources

The MIT license covers original WalkEdit code. External resources retain their applicable terms.

| Resource | Use | Terms and source |
| --- | --- | --- |
| KTH Actions | Video source for the SMPL-X demo | Publicly available for non-commercial use. Credit Christian Schuldt, Ivan Laptev, and Barbara Caputo, “Recognizing Human Actions: A Local SVM Approach,” ICPR 2004. [Source](https://www.csc.kth.se/cvap/actions/) |
| ACCAD Open Motion Project | BVH example and skeleton demo | CC BY 3.0. Credit ACCAD / The Ohio State University. Demonstrations crop and retime Figure Quick Walk. [Source](https://accad.osu.edu/research/motion-lab/mocap-system-and-data) |
| SMPL-X | Parametric body and mesh | Separate model terms. Obtain the body model through the official provider. [License](https://smpl-x.is.tue.mpg.de/modellicense.html) |
| MediaPipe | Landmark estimation | Upstream code and model terms apply. [Project](https://github.com/google-ai-edge/mediapipe) |
| GVHMR | Optional external recovery backend | Its code, dependencies, and weights retain upstream terms. [Project](https://github.com/zju3dv/GVHMR) |
| MotionFix / TMED | Optional inference adapter and separately downloaded checkpoint and statistics | Athanasiou et al., “MotionFix: Text-Driven 3D Human Motion Editing,” SIGGRAPH Asia 2024. [Upstream](https://github.com/athn-nik/motionfix/tree/e6b437e6a17f26b2066f9c142600146f035da6bf) · [Code license](docs/licenses/MotionFix.txt). The upstream README describes non-commercial scientific research use. Review [MotionFix terms](https://motionfix.is.tue.mpg.de/license.html) before use. |
| OpenAI CLIP ViT-L/14 | Tokenizer for the text encoder in TMED | [Model card](https://huggingface.co/openai/clip-vit-large-patch14) · [CLIP license](https://github.com/openai/CLIP/blob/main/LICENSE) |
| Three.js and OrbitControls | Local 3D playback, version 0.180.0 | [MIT license](web/vendor/three.LICENSE.txt) · [Source](https://github.com/mrdoob/three.js/tree/r180) |

The hero image, SMPL-X GIF, and SMPL-X MP4 show the reconstructed KTH demonstration. Segment comparison media show modified ACCAD motion. These demonstration outputs retain applicable source and model conditions.

Raw datasets, body models, pretrained weights, and generated parameter tensors are stored outside the tracked source tree.

The bundled `web/walk-demo.json` is a cropped, centered and retimed joint animation derived from Figure Quick Walk by ACCAD / The Ohio State University, licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

The regression and covariance statistics in `walkedit/gait_stats.json` are derived from Figure Quick Walk by ACCAD / The Ohio State University ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)). See [fitting details](docs/GENERATION.md).
