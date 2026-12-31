# RRCLIP

RRCLIP is a compact, public-code baseline for detecting interpolated frames in
six-frame video windows. It combines a frozen CLIP ViT-B/32 image encoder,
a temporal frame-token encoder, four CLIP-initialized temporal Transformer
blocks, frame-level contrastive learning, and an optional class-conditional
domain adversary.

This repository contains code only. It does not include datasets, frame lists,
checkpoints, or pretrained weights. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for upstream attribution and license terms.

## Setup

Use Python 3.8 or later and install the listed dependencies:

```bash
python -m pip install -r requirements.txt
```

The code uses the public OpenAI CLIP ViT-B/32 archive. On first use,
`rrclip.backbone.load_clip` downloads it to the standard Torch Hub checkpoint
cache and checks its SHA-256. To use an existing copy, pass
`--clip /path/to/ViT-B-32.pt` to a command. The public CLIP weights have their
own terms. This project does not redistribute them.

## Prepare a frame list

The raw frame list has one chronologically ordered frame path and one binary
label per line:

```text
frames/video_a/000001.png 0
frames/video_a/000002.png 1
frames/video_a/000003.png 0
```

Label `1` means an interpolated frame. Label `0` means an original frame.
Paths may be absolute or relative to the raw list's directory. Paths cannot
contain whitespace.

Make overlapping windows:

```bash
python prepare_index.py \
  --input data/train_frames.txt \
  --output indices/train.txt \
  --frames 6 \
  --stride 1
```

Each output row contains six `path:frame_label` items followed by a window
label. A window is positive when any of its frames is interpolated. Frames are
grouped by their parent video directory, and their order in the input list is
preserved. Supply `--root data` when both raw input paths and generated index
paths should be relative to the same shared root.

## Train

Each index passed to `--train-index` is one domain:

```bash
python train.py \
  --train-index indices/original.txt indices/interpolated_source.txt \
  --domain-adversarial \
  --output runs/rrclip
```

The optional domain adversary learns a separate source discriminator for real
and interpolated windows and reverses its gradients into the frame encoder.
Without `--domain-adversarial`, training uses the frame encoder, text prompts,
and classification head.

By default, validation holds out whole video directory names across all
training sources. This prevents nearby overlapping windows from being split
between training and validation. For datasets that reuse video directory
names for unrelated clips, use explicit video groups in your own split lists.
You can disable the automatic holdout with `--val-ratio 0`, or provide one or
more explicit validation lists with `--val-index`.

Useful training options:

- `--root PATH` resolves relative frame paths against a shared directory.
- `--clip PATH` selects a local ViT-B/32 archive.
- `--frames N` changes the fixed window length.
- `--temporal-lr-factor X` optionally fine-tunes the temporal Transformer.
  It is frozen by default.
- `--context-tokens 0` disables learned text context tokens.
- `--domain-weights REAL FAKE` and `--grl REAL FAKE` set the per-class
  domain-loss weights and gradient-reversal strengths.

Checkpoints omit the frozen CLIP weights and dataset paths. Keep the CLIP
archive available for inference. The most accurate validation checkpoint is
saved as `best.pt`, and the last epoch as `last.pt`.

## Evaluate and predict

Evaluate labeled windows and optionally write a CSV containing the window
number, label, prediction, and interpolation score. Frame paths are not written
to this file.

```bash
python evaluate.py \
  --checkpoint runs/rrclip/best.pt \
  --test-index indices/test.txt \
  --predictions runs/rrclip/test_scores.csv
```

A checkpoint trained from the original project can also be evaluated directly.
For example, provide the old `best_acc_nonzero_perlabel.pt` file as
`--checkpoint`. The original checkpoint and its argument dictionary are
needed. Inference for original checkpoints preserves their saved prompt
embeddings and architecture.

Predict an unlabeled window by listing its frames in chronological order:

```bash
python predict.py \
  --checkpoint runs/rrclip/best.pt \
  frames/video_a/000001.png frames/video_a/000002.png \
  frames/video_a/000003.png frames/video_a/000004.png \
  frames/video_a/000005.png frames/video_a/000006.png
```

## Synthetic command-line example

The example creates temporary synthetic images and two window lists. It
contains no dataset samples.

```bash
python examples/make_demo.py
python prepare_index.py --input demo/source0.txt --output demo/source0.windows
python prepare_index.py --input demo/source1.txt --output demo/source1.windows
python train.py \
  --train-index demo/source0.windows demo/source1.windows \
  --domain-adversarial \
  --epochs 1 \
  --output runs/demo
python evaluate.py \
  --checkpoint runs/demo/best.pt \
  --test-index demo/source0.windows demo/source1.windows
```

The demo creates a new `demo/` directory and stops if it already exists.

## Method and reproducibility

The public training path is based on the six-frame `seqTransf` and
class-conditional domain-adversarial experiment in the source project. Its
main dimensions and starting values match that experiment, including the
ViT-B/32 backbone, 256-dimensional frame-token bottleneck, eight learned
context tokens, batch size 128, 100 epochs, learning rate 0.01, weight decay
1e-5, and cosine decay.

The public training path also resolves important inconsistencies in the
original scripts. It updates the learned prompt and classification-head
parameters, uses the same text-similarity logits for video-text contrastive
training and evaluation, and applies the frame-level contrastive loss without
invalid self-pair arithmetic. Temporal Transformer fine-tuning is opt-in.
Training runs and metrics can therefore differ from the historical
checkpoints.

Historical checkpoint compatibility was checked by comparing frame tokens and
classification logits from the original inference scripts. On sampled CUDA
windows, predictions matched. Logit differences were at most about
4.1e-6.

The old validation flow randomly split adjacent windows, which can share
frames between the two splits. RRCLIP holds out whole video groups by default.
Metrics from the old split may therefore be higher than metrics from the
grouped split.

Run unit tests with:

```bash
python -m unittest discover -s tests -v
```
