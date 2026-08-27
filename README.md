# Unified Multitask Representation and Transfer Learning

TensorFlow/Keras implementation of the unified visual-linguistic multitask model published as:

> **Leta Yobsan Bayisa, Weidong Wang, Qingxian Wang, Chiagoziem C. Ukwuoma,
> Hirpesa Kebede Gutema, Ahmed Endris, Turi Abu.**
> *Unified deep learning model for multitask representation and transfer learning:
> image classification, object detection, and image captioning.*
> International Journal of Machine Learning and Cybernetics **15**, 4617-4637 (2024).
> DOI: [10.1007/s13042-024-02177-5](https://doi.org/10.1007/s13042-024-02177-5)

One shared backbone, encoder-decoder and task-query system handles image classification,
object detection and image captioning, and extends to new tasks by fine-tuning with a
task-specific query index.

## Contents

- [Architecture](#architecture)
- [Configuration](#configuration)
- [Installation](#installation)
- [Repository layout](#repository-layout)
- [Dataset setup](#dataset-setup)
- [Training](#training)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Adversarial attack and defense](#adversarial-attack-and-defense)
- [Backbone ablations](#backbone-ablations)
- [Results](#results)
- [Implementation notes](#implementation-notes)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [License](#license)

## Architecture

![Multitask visual-linguistic encoder-decoder model with modified DenseNet201 backbone](assets/fig1_architecture.jpg)

A DenseNet201 backbone extracts image features, which are encoded in parallel with the text
prefix and concatenated into one memory bank. A task-specific query embedding, selected by
task index, drives the cross-attention decoder and its output head. Classification and
detection read image memory only; captioning reads image and text memory.

<details>
<summary>Figure 2 — backbone feature path</summary>

![Efficient backbone for the multitask visual-linguistic model](assets/fig2_backbone.jpg)

</details>

<details>
<summary>Figure 3 — encoder-decoder detail</summary>

![Adaptive encoder-decoder with multi-head attention and task-specific queries](assets/fig3_encoder_decoder.jpg)

</details>

Figures are from the published article
(DOI [10.1007/s13042-024-02177-5](https://doi.org/10.1007/s13042-024-02177-5),
© The Author(s), under exclusive licence to Springer-Verlag GmbH Germany, part of Springer
Nature 2024).

## Configuration

`configs/paper.yaml` holds the common hyperparameters (Table 1 of the paper). The
per-dataset configs (`configs/cifar10.yaml`, `configs/caltech101.yaml`, and so on) carry the
same values and exist as starting points for per-task overrides.

| Setting | Value |
|---|---:|
| Backbone | DenseNet201 |
| Image/text encoder layers | 8 |
| Decoder layers | 8 |
| Self-attention heads | 4 |
| Cross-attention heads | 1 |
| Embedding dimension | 712 |
| MLP dimension | 256 |
| Task-head hidden width | 512 |
| Learning rate | 3e-5 |
| Weight decay | 1e-4 |
| Batch size | 16 |
| Epochs | 50 |
| Vocabulary size | 10,000 |
| Maximum sequence length | 100 |
| Dropout | 0.2 |
| Image size, CIFAR-10 / CIFAR-100 | 32 x 32 x 3 |
| Image size, Caltech-101 | 224 x 224 x 3 |
| Image size, Flickr8k / Flickr30k | 299 x 299 x 3 |

## Installation

Python 3.10 or 3.11, with TensorFlow 2.16 or newer (`tensorflow>=2.16,<3.0`). TensorFlow
2.16 is the first release to ship Keras 3; earlier releases use Keras 2 and are not
supported.

```bash
git clone https://github.com/yobsanb12/unified-multitask-learning.git
cd unified-multitask-learning
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e .
```

Add the `dev` extra (`python -m pip install -e ".[dev]"`) for `ruff` and `pytest`.

Or with Conda:

```bash
conda env create -f environment.yml
conda activate unified-mtl
pip install -e .
```

`make lint` and `make test` run `ruff check src scripts tests` and `pytest`; `make check`
runs both.

## Repository layout

```text
.
├── assets/               # architecture figures
├── configs/              # paper.yaml plus per-dataset starting configs
├── scripts/              # training, inference and evaluation entry points
├── src/unified_mtl/
│   ├── adversarial/      # FGSM attack and adversarial fine-tuning
│   ├── data/             # augmentation, CIFAR, Flickr caption and Caltech-101 loaders
│   ├── models/           # backbone, positional encoding, transformer, heads, unified model
│   ├── training/         # losses, metrics, optimizer, callbacks, detection trainer
│   ├── utils/            # io helpers and detection visualization
│   ├── config.py         # dataclass config schema and YAML loading
│   └── seed.py           # global seeding
├── tests/                # config, loss, metric, caption-data and model-shape tests
├── CITATION.cff
├── environment.yml
├── pyproject.toml
└── requirements.txt
```

## Dataset setup

Datasets are not redistributed here. Keep data outside Git and pass paths to the scripts.

**CIFAR-10 / CIFAR-100** need no manual download; Keras fetches them on first use.
CIFAR-100 uses the standard fine labels (100 classes).

**Flickr8k** — the parser accepts token lines of the form
`1000268201_693b08cb0e.jpg#0<TAB>A child in a pink dress is climbing stairs.`

```text
data/flickr8k/
├── Images/
│   ├── 1000268201_693b08cb0e.jpg
│   └── ...
└── Flickr8k.token.txt
```

**Flickr30k** — ordinary CSV files and the frequently distributed pipe-separated
`results.csv` are both supported, provided the columns can be identified as an image
filename plus a caption/comment/sentence.

```text
data/flickr30k/
├── flickr30k_images/
│   ├── 1000092795.jpg
│   └── ...
└── results.csv
```

**Caltech-101** needs both the image archive and the official bounding-box annotations. The
loader reads `box_coord` from the MATLAB files and handles the historical
annotation-directory aliases for `airplanes`, `Faces`, `Faces_easy` and `Motorbikes`.

```text
data/caltech101/
├── 101_ObjectCategories/
│   ├── airplanes/
│   │   ├── image_0001.jpg
│   │   └── ...
│   └── ...
└── Annotations/
    ├── Airplanes_Side_2/
    │   ├── annotation_0001.mat
    │   └── ...
    └── ...
```

**OCT, LC25000, COVID-19 and BreakHis** extend the model to medical image classification and
FGSM attack/defense, through a Keras-style class-folder dataset:

```text
data/my_medical_dataset/
├── class_a/
│   ├── image1.png
│   └── ...
└── class_b/
    └── ...
```

## Training

Classification, switching `--config` and `--dataset` to `cifar100` for CIFAR-100:

```bash
python scripts/train_classification.py \
  --config configs/cifar10.yaml \
  --dataset cifar10 \
  --output runs/cifar10
```

The 25-epoch fine-tuning stage continues from a saved checkpoint. Same-task resume loads
strictly; when transferring to a task head of a different shape, add `--skip-mismatch` and
review the weight-loading warnings:

```bash
python scripts/train_classification.py \
  --config configs/cifar10.yaml \
  --dataset cifar10 \
  --weights runs/cifar10/best.weights.h5 \
  --epochs 25 \
  --output runs/cifar10_finetune
```

The same script trains a class-folder dataset by swapping `--dataset` for `--dataset-dir`:

```bash
python scripts/train_classification.py \
  --config configs/paper.yaml \
  --dataset-dir data/my_medical_dataset \
  --head medical_task \
  --image-size 224 224 \
  --output runs/medical_task
```

Caltech-101 detection:

```bash
python scripts/train_detection.py \
  --config configs/caltech101.yaml \
  --root data/caltech101 \
  --output runs/caltech101_detection
```

Captioning, switching config and paths for Flickr30k:

```bash
python scripts/train_captioning.py \
  --config configs/flickr8k.yaml \
  --images data/flickr8k/Images \
  --captions data/flickr8k/Flickr8k.token.txt \
  --output runs/flickr8k
```

Joint training over any combination of the tasks, each updating the shared encoders,
decoder and task queries plus its own head:

```bash
python scripts/train_multitask.py \
  --config configs/paper.yaml \
  --cifar10 \
  --cifar100 \
  --caltech-root data/caltech101 \
  --flickr-images data/flickr8k/Images \
  --flickr-captions data/flickr8k/Flickr8k.token.txt \
  --output runs/multitask
```

## Inference

```bash
python scripts/predict_classification.py \
  --config runs/cifar10/resolved_config.yaml \
  --weights runs/cifar10/best.weights.h5 \
  --classes runs/cifar10/classes.json \
  --head cifar10 \
  --image path/to/image.png \
  --image-size 32 32
```

Detection takes `--save-plot out.png` to write the image with its predicted box drawn on it:

```bash
python scripts/predict_detection.py \
  --config runs/caltech101_detection/resolved_config.yaml \
  --weights runs/caltech101_detection/best.weights.h5 \
  --classes runs/caltech101_detection/classes.json \
  --image path/to/image.jpg
```

Captioning decodes greedily; `--top-k K` and `--temperature` switch to sampling:

```bash
python scripts/predict_caption.py \
  --config runs/flickr8k/resolved_config.yaml \
  --weights runs/flickr8k/best.weights.h5 \
  --vocabulary runs/flickr8k/vocabulary.txt \
  --image path/to/image.jpg
```

## Evaluation

`evaluate_captioning.py` scores the validation split and takes the same `--top-k` and
`--temperature` flags:

```bash
python scripts/evaluate_captioning.py \
  --config runs/flickr8k/resolved_config.yaml \
  --weights runs/flickr8k/best.weights.h5 \
  --vocabulary runs/flickr8k/vocabulary.txt \
  --images data/flickr8k/Images \
  --captions data/flickr8k/Flickr8k.token.txt
```

BLEU-4 and ROUGE-1 are implemented directly. CIDEr follows the averaged-cosine form given in
Eq. 14 of the paper rather than TF-IDF-weighted CIDEr-D.

## Adversarial attack and defense

Evaluate FGSM across the reported perturbation levels:

```bash
python scripts/evaluate_fgsm.py \
  --config runs/medical/resolved_config.yaml \
  --weights runs/medical/best.weights.h5 \
  --dataset-dir data/medical_dataset \
  --head medical_dataset \
  --image-size 224 224 \
  --epsilons 0.1 0.2 0.4 0.6 0.8
```

Adversarial fine-tuning trains on a mix of clean and FGSM-perturbed batches:

```bash
python scripts/adversarial_finetune.py \
  --config runs/medical/resolved_config.yaml \
  --weights runs/medical/best.weights.h5 \
  --dataset-dir data/medical_dataset \
  --head medical_dataset \
  --output runs/medical/fgsm_defended.weights.h5 \
  --epsilon 0.1
```

## Backbone ablations

`build_backbone()` supports the families evaluated in the ablation tables: DenseNet201
(default), DenseNet169, ResNet50, VGG16, EfficientNetB1, EfficientNetB2, EfficientNetV2B0,
EfficientNetV2S, EfficientNetV2L, MobileNet, and ConvNeXtLarge where the installed
TensorFlow/Keras release provides it. Copy a config and change only:

```yaml
model:
  backbone: resnet50
```

## Results

Reported in the paper.

Classification, 50 epochs (Table 2) and 25-epoch fine-tuning (Table 3):

| Dataset | Loss | Accuracy | Top-1 | Top-5 | Fine-tuned loss | Fine-tuned accuracy | Fine-tuned eval loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 0.19 | 99.98 | 99.98 | 99.90 | 0.048 | 99.99 | 0.12 |
| CIFAR-100 | 0.79 | 95.43 | 94.92 | 97.32 | 0.030 | 99.96 | 0.15 |

Detection (Table 4):

| Dataset | Training loss | Validation loss | IoU |
|---|---:|---:|---:|
| Caltech-101 | 0.0233 | 0.0015 | 91.73 |

Captioning (Table 5):

| Dataset | Loss | BLEU-4 | ROUGE-1 | CIDEr |
|---|---:|---:|---:|---:|
| Flickr8k | 0.55 | 41.64 | 0.84 | 74.5 |
| Flickr30k | 0.52 | 33.42 | 0.82 | 68.9 |

FGSM accuracies on COVID-19, LC25000, OCT and BreakHis at epsilon in
{0.1, 0.2, 0.4, 0.6, 0.8} are in Table 12; `scripts/evaluate_fgsm.py` reproduces them.

## Implementation notes

**Image tokenization.** The final backbone feature map is projected with a 1x1 convolution
to the 712-dimensional embedding, and each spatial location becomes a token. A different
tokenization only requires changing `ImageEncoder` / `build_backbone`; the encoder, decoder
and heads are unaffected.

**Positional encoding.** Sinusoidal by default; set `model.positional_encoding: learned` for
trainable embeddings.

**Optimizer.** `AdamW`, so the configured `weight_decay=1e-4` is decoupled. Gradient
clipping is off unless `training.clipnorm` is set.

**Backbone freezing.** The ImageNet-pretrained backbone is frozen by default
(`freeze_backbone: true`) and kept in inference mode so its BatchNorm statistics do not
drift. Set it to `false` to fine-tune end to end.

**Normalization.** LayerNorm after each residual attention/FFN sublayer, with optional
BatchNorm afterwards (`use_batch_norm: true` by default).

**Detection.** One query per image, matched to the single annotated Caltech-101 box: sparse
cross-entropy for the class, normalized XYXY boxes and Smooth-L1 localization with weight 5.
Mean IoU is tracked and early stopping monitors `val_iou`.

**Captioning.** Captions get `startseq` / `endseq` markers and are vectorized by Keras
`TextVectorization`, which lowercases and strips punctuation. Causal and padding masks are
applied to the text encoder and to caption cross-attention. `vocab_size: 10000` is a
maximum; the size actually used by the output projection is written to the run's
`resolved_config.yaml`.

**Splits.** A deterministic 10% validation split throughout, controlled by
`training.validation_fraction` and `training.seed`. Caption data is split by image rather
than by caption, so captions of the same image cannot leak across the split.

**Multitask scheduling.** Tasks are cycled round-robin with equal weight, and each dataset
repeats so finite ones do not exhaust mid-run. `--steps-per-epoch` controls epoch length.

## Reproducibility

The published experiments ran on Linux 64-bit with a single NVIDIA TITAN V (12 GB) and
CUDA 11.4.

All training entry points call `set_global_seed()`, and TensorFlow deterministic ops are
requested when supported. Bitwise determinism can still vary with TensorFlow/CUDA/cuDNN
versions and GPU kernels.

Each run writes `resolved_config.yaml`, `history.csv` (or `joint_history.tsv`),
`final.weights.h5`, `best.weights.h5` when a validation callback is used, task metadata such
as `classes.json` or `vocabulary.txt`, and evaluation metrics where available. Commit the
small config and metadata files; keep weights and datasets out of Git unless you
deliberately release them through Git LFS or a model/data host.

Validate cheaply before committing to long runs: `pytest`, then CIFAR-10, checking that loss
decreases and that a checkpoint reloads. Confirm Caltech-101 annotation discovery and the
Flickr vocabulary on a small batch before their full runs. When reporting results, record
the Git commit, Python and TensorFlow versions, CUDA/cuDNN, GPU, dataset source and split,
config, random seed and final metrics.

## Citation

```bibtex
@article{bayisa2024unified,
  title   = {Unified deep learning model for multitask representation and transfer learning: image classification, object detection, and image captioning},
  author  = {Bayisa, Leta Yobsan and Wang, Weidong and Wang, Qingxian and Ukwuoma, Chiagoziem C. and Gutema, Hirpesa Kebede and Endris, Ahmed and Abu, Turi},
  journal = {International Journal of Machine Learning and Cybernetics},
  volume  = {15},
  pages   = {4617--4637},
  year    = {2024},
  doi     = {10.1007/s13042-024-02177-5}
}
```

## License

The source in this repository is released under the MIT License. Dataset licenses remain
governed by their respective owners and terms.
