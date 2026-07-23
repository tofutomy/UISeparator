# Third-party notices

UI Separator uses the following third-party software. Model weights are not
bundled and retain the licenses shown by the model manager before download.

## llama.cpp

- Project: <https://github.com/ggml-org/llama.cpp>
- Bundled version: `b9637` (`aedb2a5`)
- License: MIT
- Full license text: `runtime/llama/win-x64-cuda12/LICENSE`

The portable build includes the official Windows x64 CUDA 12.4 archives and a
per-file SHA256 manifest generated only after both release archives pass their
published checksums.

## Segment Anything 2.1

- Project: <https://github.com/facebookresearch/sam2>
- Model: <https://huggingface.co/facebook/sam2.1-hiera-large>
- License: Apache License 2.0

The weights are downloaded to the configured model root and are not bundled
with the portable application.

## Hugging Face Transformers

- Project: <https://github.com/huggingface/transformers>
- License: Apache License 2.0

SAM 2.1 automatic mask generation runs in an isolated local GPU process. The
portable application reuses the configured local ComfyUI distribution's CUDA
Python runtime; it does not modify ComfyUI workflows or require SAM nodes.
