# Part A — saved checkpoints

Two detectors trained on vast.ai for the courtesy/legal amount localization task,
pulled back to this laptop on **2026-05-09**. Both source instances were destroyed
afterwards.

| File                          | Size | Architecture                          | Purpose                            |
|-------------------------------|------|---------------------------------------|------------------------------------|
| `doclayout_yolo_best.pt`      | 39M  | DocLayout-YOLO (YOLOv10 + G2L_CRM)    | Primary 2-class detector           |
| `doclayout_yolo_last.pt`      | 39M  | DocLayout-YOLO                        | Last epoch (73)                    |
| `yolo11m_courtesy_best.pt`    | 39M  | YOLO11m, single-class, imgsz 1280     | Courtesy specialist                |
| `yolo11m_courtesy_last.pt`    | 39M  | YOLO11m                               | Last epoch (47)                    |
| `partb_crnn_best.pt`          | 33M  | CRNN (CNN + 2× BiLSTM + CTC, vocab 12) | Part B courtesy recognition       |
| `partb_crnn_last.pt`          | 33M  | CRNN                                  | Last epoch (50)                    |
| `bootstrap34_yolo11n_best.pt` | 5.3M | YOLO11n, 34-image bootstrap           | Pre-annotation scaffolding (obsolete) |

Full per-epoch metrics, args, and training plots are kept under
`runs/doclayout_yolo_v1/run/` and `runs/yolo11m_courtesy_v1/run/`. TensorBoard
event files are included so the curves are reproducible locally with
`tensorboard --logdir runs/doclayout_yolo_v1/run`.

## DocLayout-YOLO — primary 2-class detector

Pretrained on DocSynth-300K + DocLayNet, fine-tuned on our 1620-train / 180-val
split with 2 classes (legal=0, courtesy=1).

**Setup**

- Backbone weights: `doclayout_yolo_docstructbench_imgsz1024.pt` (Hugging Face)
- Image size: 1024, AMP on, batch 8
- Optimizer: SGD, cosine LR
- Hardware: 1× RTX 4090 (vast.ai), instance `36358936`

**Result (val, 180 images)**

| Selection criterion | Epoch | mAP50  | mAP50-95 | Precision | Recall |
|---------------------|-------|--------|----------|-----------|--------|
| best mAP50-95       | 53    | 0.9312 | 0.6236   | 0.8845    | 0.9009 |
| best mAP50          | 34    | 0.9413 | 0.5943   | 0.8719    | 0.9019 |
| last (epoch 73)     | 73    | 0.9292 | 0.6107   | 0.8913    | 0.9171 |

`best.pt` is the epoch-53 snapshot. The brief-spec eval (Acc@IoU per class)
on val and on the 600-image test set is in
`results/parta_doclayout_val_epoch28/`, `results/parta_doclayout_test/`, and
`results/parta_doclayout_test_snapped/`.

**Test-set headline (600 images, raw → snapped width/height fix on courtesy):**

| Class    | Mean IoU raw | Mean IoU snap | Acc@IoU0.50 raw → snap | Acc@IoU0.75 raw → snap |
|----------|--------------|---------------|------------------------|------------------------|
| courtesy | 0.482        | 0.660         | 43.17% → 84.83%        | 7.33% → 30.50%         |
| legal    | unchanged    | unchanged     | unchanged              | unchanged              |

The snap fix corrects an annotation-protocol shift between train and test (test
labels box the entire S.R. rectangle; train labels box the digits) — see
`docs/APPROACH.tex` §6 for the full discussion.

## YOLO11m — courtesy specialist (single-class)

Hypothesis: doc-pretrained DocLayout overcrops the small courtesy region;
plain YOLO at higher resolution should fit it better.

**Setup**

- Backbone: `yolo11m.pt` (Ultralytics, COCO pretrained)
- Image size: 1280, AMP on, batch 8
- Single class (courtesy), built from `dataset/yolo_courtesy/` (class 1 → 0
  remap, JPEG-converted to avoid 1-channel grayscale crashes)
- Hardware: 1× RTX 4090 (vast.ai), instance `36364155`

**Result (val, 180 images)**

| Selection criterion | Epoch | mAP50  | mAP50-95 | Precision | Recall |
|---------------------|-------|--------|----------|-----------|--------|
| best mAP50-95       | 27    | 0.8715 | 0.5050   | 0.7986    | 0.7944 |
| best mAP50          | 26    | 0.8756 | 0.4889   | 0.8471    | 0.8004 |

The run was scheduled for 100 epochs but crashed at epoch 48 because a
grayscale TIF leaked back into the dataloader (the JPEG conversion fix didn't
catch one image). `best.pt` (epoch 27 by Ultralytics' selection on
mAP50-95) was already written before the crash.

For the report this is enough — courtesy specialist underperforms DocLayout
on val (mAP50 0.87 vs 0.93). The architecture-comparison conclusion is
already established and we do not need to re-train.

## How to reproduce locally

```bash
# DocLayout val eval (re-runs against the saved best.pt)
python scripts/predict_doclayout.py \
    --checkpoint models/doclayout_yolo_best.pt \
    --image-dir  CheckImages \
    --image-list dataset/splits/val.txt \
    --out        runs/doclayout_yolo_v1/val_predictions.json

python scripts/parta_eval.py \
    --predictions runs/doclayout_yolo_v1/val_predictions.json \
    --gold-dir    dataset/BoundingBoxes \
    --image-dir   CheckImages \
    --out-dir     results/parta_doclayout_val
```

## Part B — CRNN courtesy recognition

Vocab: `0..9` + `.` + CTC blank = 12 classes. Architecture is the published
baseline (Ali et al. 2024): small CNN backbone → 2-layer BiLSTM (hidden 256) →
linear head, trained with CTC loss. Input crops resized to height 48 px.

**Setup**

- Backbone: scratch CNN (no pretrain), trained for 50 epochs with AdamW (lr
  1e-3, weight decay 1e-4, cosine schedule) and CTCLoss (blank=0).
- Hardware: 1× A100 SXM4 40GB (vast.ai), instance `36406337`. Run took ~100 s.
- Code provenance: `runs/partb_crnn_v1/CODE_STATE.json` (git sha + dirty flag +
  patches.zip sha256).

**Result**

| Metric                  | Val (180) | Test (600) | Paper (val) |
|-------------------------|-----------|------------|-------------|
| Strict amount accuracy  | 75.56%    | **84.00%** | 85%         |
| Lenient (post-sanitize) | 75.56%    | 84.00%     | —           |
| Mean CER                | 11.0%     | **4.59%**  | 5.9%        |
| Failure-type breakdown  | 179 ok / 1 multi_period | 599 ok / 1 trailing_period | — |

Test exceeds val because the held-out test split has 0 decimal cases (the
distribution is simpler — only integer amounts, vs. 7% decimal in train/val).

**Residual errors (analysis for §6)**

Top worst cases on test all share the same failure mode: digit-count
miscounting on round amounts. Examples: `1000`→`1`, `5000`→`5`, `1300`→`130000`,
`10000`→`600`. The model gets the first non-zero digit right but loses the
trailing zeros (or hallucinates extra ones). Length-prior + cross-correction
with Part C's word amount (where `ألف` unambiguously encodes magnitude) is the
clear fix — that becomes the Part D bonus.

**To reproduce**

```bash
python scripts/eval_partb.py --checkpoint models/partb_crnn_best.pt --split val
python scripts/eval_partb.py --checkpoint models/partb_crnn_best.pt --split test
```

## vast.ai instances destroyed

Source instances were torn down after each pull:

- `36358936` (ssh3.vast.ai:38936) — DocLayout primary
- `36364155` (ssh7.vast.ai:14154) — Courtesy specialist
- `36406337` (ssh6.vast.ai:16336) — Part B CRNN
