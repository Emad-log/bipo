# Evaluation

All numbers below come from one locked protocol, applied the same way to every run in this project and to the outside
reference. Raw outputs for the 1B are in [`eval/results/`](eval/results).

## Protocol

| item | setting |
|---|---|
| captions | the first 1,024 images of our COCO 2017 test split (4,000 images held out from val2017, never trained on), caption 0 of each. The exact list is [`eval/coco_test_1024.json`](eval/coco_test_1024.json). |
| samples | one image per caption, seed 1234, temperature 1, no top-k / top-p, classifier-free guidance cfg 3 and cfg 6. No re-rolls, no best-of-n. Every cfg that was sampled is reported. |
| text alignment | CLIP ViT-B/32 (OpenAI weights, `ViT-B-32-quickgelu`) **32-way caption retrieval R@1**: for each image, is its own caption ranked first among 32 (itself + 31 fixed distractor captions)? Chance = 1/32 = 0.031. Real photos score 0.902 on the same task. |
| image quality | **FID at 64x64**, 1,024 generated images vs the 4,000 test photos (center 64 crop), InceptionV3 pool3 (`pytorch-fid`). Floor = 1,024 real *training* photos vs the same reference (mean of 3 draws) = 39.1. Standard error from a 20-resample bootstrap over the generated images. |
| likelihood | **image bits per byte** on 128 fixed COCO val images: the negative log-likelihood of the 12,288 image bytes given the true caption and the true thumbnail, in bits, divided by 12,288. |
| checkpoint | the final EMA weights (step 1,093,750). Mid-run evals (which sampled some test captions) were used for monitoring only, not to choose a checkpoint. |

These FIDs are at 64x64 with n=1,024. They are **not comparable** to published COCO FID-30k numbers at 256px.

## Results

| model | params | architecture | training data | images seen | compute | val image bits/byte | FID cfg3 / cfg6 | CLIP R@1 cfg3 / cfg6 |
|---|---:|---|---|---:|---|---:|---|---|
| **BIPO-1B (this release)** | 970M | 4x4-pixel block patches (578 global positions) | COCO + CC3M + CC12M + Megalith-10m | 70M | 8 GPUs, ~2 days, ~$262 | **3.066** | **46.6 ± 0.9 / 49.8 ± 1.1** | **0.888 / 0.919** |
| earlier 400M run | 400M | 12-byte patches (~1,350 global positions) | COCO + CC3M | 10M | ~$88 | 3.108 | 84.6 / 75.6 | 0.480 / 0.551 |
| earlier 91M run, 10M images | 91M | 12-byte patches | COCO + CC3M | 10M | ~$28 | 3.161 | 111.9 / 96.6 | 0.333 / 0.412 |
| earlier 91M run, COCO only | 91M | 12-byte patches | COCO | 0.9M | ~$9 | 3.260 | 75.6 / 77.2 | 0.446 / 0.480 |
| GLIDE (filtered) base 64px, outside reference | 385M | pixel diffusion + text transformer | OpenAI filtered web set (no people) | n/a | n/a | n/a | 66.9 / 72.3 | 0.771 / 0.800 |
| real COCO photos | | | | | | | floor 39.1 | 0.902 |

FID standard errors for the earlier rows were about 1 to 1.5. Only the 1B weights are released. The 91M 10M-image and 400M val bits/byte are at their lowest-bpd checkpoints (6.67M and 5.0M images); at the end of those runs they were 3.169 and 3.129. The $262 figure is GPU time for the 1B run (about $270 including a failed first attempt, data preparation and probes). The project has used about $1,446 of rented GPU time since October 4, plus $170 to $200 in September with some costs unrecorded.

Notes and caveats:

- **CLIP R@1 is saturated.** The 1B at cfg 6 (0.919) is at the real-photo ceiling (0.902) on this 32-way task, so this
  metric cannot separate further gains. A harder text-alignment test (more distractors, hard negatives, another scorer)
  has not been run.
- **Many things changed at once between rows.** The 1B differs from the 400M in size, architecture (block patches vs
  12-byte patches), data (adds CC12M and Megalith-10m) and length (7x more images). The table shows where each run landed,
  not which change mattered.
- **GLIDE is a reference point, not a matched baseline.** It is pixel-space diffusion with a learned text encoder, trained
  on a different dataset with people filtered out, while many COCO captions show people. BIPO-1B also trained on
  COCO train (2% of each epoch, so each COCO train image was seen about 12 times), and GLIDE never saw COCO; that favours
  BIPO-1B on COCO FID. We do not claim to have matched or beaten GLIDE. We ran the official filtered base model (100 respaced steps, guidance 3 and 6, one sample per
  caption) through the same scorer on a rebuilt copy of the eval pack: the captions and FID reference images are identical
  (checked by hash), and re-scoring the 1B's saved samples on that pack reproduced its R@1 exactly. GLIDE's FID floor on
  that pack was 39.5 vs 39.1. The GLIDE sampling script is not part of this repo.
- **No matched tokenized baseline.** We did not train a VQ/FSQ-token model with the same compute and data, so this release
  does not show that bytes beat tokens. It shows that raw bytes work at this scale.
- **cfg 6 vs cfg 3** for the 1B: R@1 +0.031 (95% CI +0.011 to +0.052, paired bootstrap), FID slightly worse. Use cfg 3
  for natural images, cfg 6 when the caption matters more.
- **One training seed.** Run-to-run spread is unknown.
- **One test photo is also in the training set** (see below). With 1 of 1,024 images, the effect on scores is negligible.

## Memorization check

Question: does the model copy training images?

Method ([`training/evaluation/mem_check.py`](training/evaluation/mem_check.py)): for each of the 2,048 generated eval
images (1,024 captions x cfg 3 and 6) we searched **all 22,959,181 training images** for the nearest neighbour, by CLIP
ViT-B/32 cosine similarity and by pixel distance on 32x32 thumbnails. The top 20 candidates from each search were then
re-scored with a second model, DINOv2 ViT-S/14, which is sensitive to near-duplicates. As a **control**, we ran the same
search for the 1,024 *real* test photos of the same captions, which the model never saw. If the model copied, its images
would sit much closer to the training set than real unseen photos do.

| query set | DINOv2 best-match similarity, median / 99th pct / max | near-copies (DINOv2 >= 0.95) | above the control's 99th percentile (DINOv2) | closer than the closest control image (pixel RMSE) |
|---|---|---:|---:|---:|
| generated, cfg 3 | 0.64 / 0.89 / 0.91 | 0 | 0 | 0 |
| generated, cfg 6 | 0.67 / 0.87 / 0.90 | 0 | 0 | 0 |
| real test photos (control) | 0.69 / 0.91 / 1.00 | 1 | 11 (about 1% by construction) | n/a |

Result: **no evidence of memorization.** The generated images are slightly *less* similar to the training set than real
unseen photos are. The closest pairs share a scene type (surfers, baseball batters, graffiti walls) with different people
and poses. The pixel-closest generated images are flat skies, snow and grass. Full numbers:
[`eval/results/memcheck-summary.json`](eval/results/memcheck-summary.json).

![The 16 generated images most similar to any training image (left of each pair) next to that training image (right)](assets/memorization-check.png)

**Train/test overlap found:** one real COCO test photo has an exact duplicate (DINOv2 1.00, pixel RMSE 0.001) among the
**COCO 2017 train** images we trained on. Our test split comes from COCO val2017, and COCO's own train and val sets share a
few near-identical photos; our web-data dedup step did not check COCO train against COCO val. It is 1 of the 1,024 eval
images.

Limits of this check: it looks for near-copies of whole images at 64px. It does not test for memorized faces, logos,
artwork styles or text, and it covers the 2,048 eval samples, not arbitrary prompts.

## Reproducing the numbers

You need a GPU, the released weights, and COCO 2017 (`train2017.zip`, `val2017.zip`, `annotations_trainval2017.zip`).
The original run sampled 1,024 images per cfg in about 4 minutes on one H200 in bf16.

```bash
pip install -r requirements.txt -r training/requirements.txt
unzip annotations_trainval2017.zip      # creates annotations/

# 1) Build the 64px COCO eval pack (train72.npy, val72.npy, captions.json, splits.npz)
python training/data/coco64.py pack --train-zip train2017.zip --val-zip val2017.zip --ann-dir annotations --out data/coco
python training/data/coco64.py verify data/coco

# 2) Sample the 1,024 locked captions at cfg 3 and 6 (lower --batch on GPUs with less than 40 GB)
python training/evaluation/sample_released.py --weights weights/bipo-1b-ema-step1093750.safetensors \
    --evalset eval/coco_test_1024.json --out runs/eval/samples --batch 64

# 3) Score: CLIP R@1 (and the real-photo ceiling) + FID at 64px with bootstrap SE
PYTHONPATH=training/model:training/data:training/evaluation \
python training/evaluation/score_point.py --dir runs/eval/samples --data data/coco --label 1b \
    --cfgs 3 6 --seeds 1234 --out runs/eval/point.json
```

To confirm your pack matches ours, compare `inputs.val72_sha` and `inputs.captions_sha` in your `point.json` with
[`eval/results/score-1b.json`](eval/results/score-1b.json). Sampling is stochastic and the released sampler batches
differently from the training-time sampler, so your images will differ pixel for pixel from ours; FID and R@1 should agree
within about the bootstrap SE.

The memorization check needs the packed training set (about 23M images at 72x72, roughly 360 GB), so it is the expensive
part to reproduce: `python training/evaluation/mem_check.py --mix <packed web data> --coco data/coco --samples runs/eval/samples --out runs/memcheck`.
