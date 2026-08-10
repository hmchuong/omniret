# OmniRet: Efficient and High-Fidelity Omni Modality Retrieval

[![arXiv](https://img.shields.io/badge/arXiv-2603.02098-b31b1b.svg)](https://arxiv.org/abs/2603.02098)
[![Project](https://img.shields.io/badge/Project-Page-1772d0.svg)](https://hmchuong.github.io/omniret/)
[![Hugging Face](https://img.shields.io/badge/🤗-Collection-ffd21e.svg)](https://huggingface.co/collections/chuonghm/omniret-cvpr26)
[![Python](https://img.shields.io/badge/Python-3.10-3776ab.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official training and [ACM benchmark](https://huggingface.co/datasets/chuonghm/ACM) evaluation code for the CVPR 2026 paper **[Efficient and High-Fidelity Omni Modality Retrieval](https://arxiv.org/abs/2603.02098)**.

![OmniRet architecture](assets/architecture.png)

## Overview

OmniRet is an instruction-aware embedding model for unified text, image, video, and audio retrieval. It accepts single-modality and composed queries, then maps every input to one normalized 4,096-dimensional vector for efficient cosine-similarity search.

The architecture addresses two bottlenecks in omni-modal retrieval:

- The **Shared Media Resampler** condenses long media-token sequences into a fixed set of 64 modality-aware latent tokens.
- **Attention Sliced Wasserstein Pooling (ASWP)** preserves fine-grained token information in a single retrieval vector.

Public artifacts are available as the [pretrained model](https://huggingface.co/chuonghm/OmniRet), [OmniRet training data](https://huggingface.co/datasets/chuonghm/OmniRet-train), and the [ACM benchmark](https://huggingface.co/datasets/chuonghm/ACM). The complete release is indexed in the [OmniRet Hugging Face collection](https://huggingface.co/collections/chuonghm/omniret-cvpr26).

## Highlights

- One embedding space for text, image, video, and audio.
- Composed queries across text and media modalities.
- About 6.4 million query-candidate pairs from 30 datasets and 15 retrieval directions.
- A two-stage curriculum that scales contrastive training while retaining efficient single-vector retrieval.
- Five ACM tasks: A,T→A, A→I, I→A, A→V, and V→A.
- Correct published candidate pools: 4,251 for A,T→A and 5,480 for each audio-visual task.

## Installation

OmniRet requires Linux, Python 3.10, a CUDA 12.8-compatible driver, and [`uv`](https://docs.astral.sh/uv/). System `ffmpeg` is recommended for raw video decoding.

```bash
git clone https://github.com/hmchuong/omniret.git
cd omniret
bash scripts/setup_env.sh
source .venv/bin/activate
```

The setup script installs the pinned PyTorch, Transformers, DeepSpeed, and FlashAttention environment and installs this repository in editable mode.

## Data

Choose a data root with `OMNIRET_HOME`; it defaults to `./data`. Download training assets and ACM independently:

```bash
bash scripts/download.sh train
bash scripts/download.sh acm
```

The training snapshot already includes the SQLite indexes and JSON/JSONL metadata used by the loaders. Training does not rebuild them.

| Artifact | Approximate local size | Default location |
| --- | ---: | --- |
| OmniRet-train | 1.90 TiB | `data/OmniRet-train-data/` |
| ACM | 12.81 GB | `data/ACM/` |
| Consolidated OmniRet checkpoint | 5.41 GB | Hugging Face cache |

`OmniRet-train` extends the original [M-BEIR/UniIR](https://github.com/TIGER-AI-Lab/UniIR) training collection with additional text, image-text, video-text, and audio data. The audio additions include AudioCaps, Clotho v2.1, WavText5K, WavCaps, and VGGSound audio-visual pairs. See the [dataset card](https://huggingface.co/datasets/chuonghm/OmniRet-train) for provenance and upstream terms.

## Training

Stage 1 warms up the shared retrieval modules on six uni-modal and text-binding tasks. Its launcher defaults to four GPUs and a global batch size of 2,048:

```bash
bash scripts/train_stage1.sh
```

Stage 2 initializes from Stage 1, adds every retrieval direction including video, and enables LoRA for the language model:

```bash
bash scripts/train_stage2.sh --stage1-checkpoint outputs/stage1
```

The Stage 2 launcher defaults to eight GPUs and a global batch size of 3,072. Both launchers accept environment overrides:

```bash
GPUS=8 PER_DEVICE_BATCH=8 SUBBATCH_SIZE=8 TARGET_GLOBAL_BATCH=2048 \
  OUTPUT_DIR=outputs/stage1 bash scripts/train_stage1.sh
```

Experiment reporting is off by default. Enable standard Weights & Biases logging explicitly:

```bash
REPORT_TO=wandb WANDB_PROJECT=omniret bash scripts/train_stage1.sh
```

Checkpoints are written to `outputs/stage1/` and `outputs/stage2/` unless `OUTPUT_DIR` is set.

## ACM evaluation

Download ACM once, then evaluate all five directions with the published checkpoint:

```bash
bash scripts/download.sh acm
bash scripts/evaluate_acm.sh --checkpoint chuonghm/OmniRet
```

Evaluate new weights by replacing the checkpoint with a local file or directory:

```bash
bash scripts/evaluate_acm.sh \
  --checkpoint outputs/stage2 \
  --output-dir outputs/acm-local
```

Set `GPUS` to use distributed encoding without reducing task coverage:

```bash
GPUS=4 bash scripts/evaluate_acm.sh --checkpoint chuonghm/OmniRet
```

The evaluator enforces the published benchmark cardinalities before encoding:

| Task | Queries | Candidates |
| --- | ---: | ---: |
| A,T→A | 4,251 | 4,251 |
| A→I | 1,292 | 5,480 |
| I→A | 1,292 | 5,480 |
| A→V | 1,292 | 5,480 |
| V→A | 1,292 | 5,480 |

Each task writes `results.json` and per-rank embedding shards below its output directory. `summary.json` combines all five results.

## Pretrained model

`OmniRetEmbedder.process()` accepts optional instructions and text plus at most one audio, image, or video input per item:

```python
import torch

from omniret import OmniRetEmbedder

model = OmniRetEmbedder("chuonghm/OmniRet", device="cuda")
embeddings = model.process(
    [
        {
            "instruction": "Retrieve media that matches this description.",
            "text": "A dog running through shallow water.",
        }
    ]
)

assert embeddings.shape == (1, 4096)
assert embeddings.dtype == torch.float32
assert torch.allclose(embeddings.norm(dim=-1), torch.ones(1), atol=1e-4)
```

Matrix multiplication between query and candidate embeddings produces cosine similarity scores.

## Results

Recall percentages for the published Stage 2 (sorry, we lost the checkpoint of the paper :'(, this is reproduction on a different cluster/smaller batch size):

| ACM task | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: |
| A,T→A | 6.821924 | 22.347683 | 32.839332 |
| A→I | 7.585139 | 21.981424 | 32.739938 |
| I→A | 6.501548 | 21.749226 | 32.585139 |
| A→V | 17.569659 | 45.201238 | 59.597523 |
| V→A | 19.349845 | 43.034056 | 56.114551 |

## Repository layout

```text
omniret/   Python package for data, modeling, training, and evaluation
scripts/   Environment, download, training, and ACM launchers
configs/   Training and retrieval instruction configuration
tests/     Maintained public regression tests
```

## Troubleshooting

- If CUDA is unavailable during setup, verify the host driver supports CUDA 12.8 and rerun `bash scripts/setup_env.sh`.
- If training runs out of memory, lower `PER_DEVICE_BATCH` and `SUBBATCH_SIZE` while keeping `TARGET_GLOBAL_BATCH` fixed.
- If Stage 2 rejects a checkpoint, pass a non-empty `model.safetensors`, `pytorch_model.bin`, or `omniret.pt` file or its containing directory.
- If media decoding fails, install system `ffmpeg` and confirm it is on `PATH`.

## Citation

If you use OmniRet, its training data, or the ACM benchmark, cite the paper:

```bibtex
@article{huynh2026omniret,
  title     = {Efficient and High-Fidelity Omni Modality Retrieval},
  author    = {Huynh, Chuong and Luong, Manh and Shrivastava},
  journal   = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## Acknowledgements

OmniRet builds on [M-BEIR/UniIR](https://github.com/TIGER-AI-Lab/UniIR), [GTE-Qwen2](https://huggingface.co/Alibaba-NLP/gte-Qwen2-1.5B-instruct), [SigLIP](https://huggingface.co/google/siglip-so400m-patch14-384), and [Qwen-Audio](https://huggingface.co/Qwen/Qwen-Audio). ACM is curated from [VGG-Sound](https://www.robots.ox.ac.uk/~vgg/data/vggsound/). We thank the authors and maintainers of every upstream dataset listed in the OmniRet-train card.

## License

The source code is released under the [MIT License](LICENSE). Model components and dataset media retain their upstream licenses and terms; see [NOTICE](NOTICE).
