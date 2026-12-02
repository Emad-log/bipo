# What worked, what didn't

BIPO went through about two months of small experiments (CIFAR-10, 3dshapes, COCO, birds) before the 1B run.
Most ideas failed. This is the short, honest list. Costs are rented-GPU dollars.

## What worked

1. **Write a thumbnail first, then the image.** Having the model emit an 8x8 colour thumbnail right after the caption,
   before any full-resolution pixel, was the single most important idea. In raster order the model "decides" the scene
   one pixel row at a time and ignores the caption; with a thumbnail it commits to layout and colours early. On held-out
   3dshapes attribute combinations it reached 99% accuracy. This is a two-level coarse-to-fine scheme, and it is trained
   with the *true* thumbnail as context; the deeper coarse-to-fine orders below failed because the model had to condition
   on its own sampled intermediate plans, which were often wrong.
2. **Warm-start the caption-to-thumbnail part.** Training from scratch on COCO, the first three pilots ignored captions
   entirely. Training the caption-to-thumbnail front on its own first, then attaching the image decoder, fixed it
   (CLIP R@1 0.46 vs chance 0.03 on the first COCO pilot that worked).
3. **Patches of bytes for the image, flat bytes for the text.** A global transformer with one position per caption /
   thumbnail byte but one position per image patch (MegaByte / H-Net style), plus a small local decoder inside each patch,
   kept the caption sharp and made 12,610-byte sequences affordable. Fixed patches beat learned chunk boundaries.
4. **Big 4x4-pixel blocks with a tiny local decoder.** For the 1B, one global position per 4x4 block (48 bytes) and a
   2-layer local decoder put almost all compute in the global model. Same exact likelihood, far fewer global positions.
5. **Classifier-free guidance at higher weight.** cfg 6 improved caption following on held-out sets for free (no
   retraining); cfg 3 stays the more natural-looking default.
6. **Scale, data and the block-patch design together.** From 91M params / 10M images to 970M params / 70M images (with
   more web data and the 4x4 block patches), FID went from 97-112 to 47-50 and CLIP R@1 from 0.33-0.41 to 0.89-0.92 under
   the same scorer. These changes were not separated.

## What didn't

- **Non-autoregressive (masked) generation** lost to autoregressive on CIFAR-10.
- **Raster order without a plan**: the model ignored colours and layout described in the caption. Longer training,
  loss upweighting and repeating the caption did not help.
- **Coarse-to-fine orders** (Adam7-style interlacing, 16x16 "plan" pyramids): worse on nearly every metric. Sampled
  intermediate plans were the weak link.
- **Lower temperature / top-p**: smeared, flat images. Top-k 64 only tied plain sampling.
- **JPEG bytes instead of raw pixels**: produced valid files but did not follow captions, and favoured duplicates.
- **Autoguidance** (a small model guiding a bigger one), **noise curricula**, **DINO feature losses**, **lookahead
  heads**, and every extra data augmentation we tried beyond random crops and flips: all worse than the plain baseline.
- **Predicting several bytes per step** (K=3, K=4) in the local decoder: faster but worse, and no warm start kept quality.
- **128x128 at ~100M params** did not beat 64x64 on matched metrics (tried twice).
- **Bigger image patches alone** (64 bytes) were only 1.2x faster.

## Process lessons

- **Pre-register pass/fail bars and enforce them in code.** Several pilots were judged on early checks that later
  reversed (a sample-size-64 metric swung from 0.125 to 0.031). Bars written before the run, checked by a script, stopped
  us from moving goalposts.
- **Lock the scorer before comparing runs.** One judge setup drifted by about 3 counts on the same samples. All numbers in
  this repo come from one locked scorer with hashed inputs.
- **Outside review before spending.** An independent review of one pilot plan found that, as built, it would have killed a
  healthy run, overspent, and lost data. Another review of this release caught a missing dataset in the data card.
- **Test the real script on CPU before renting a GPU.** A trainer fix once broke the GPU smoke test it was meant to
  pass; a tiny CPU run of the real entry point would have caught it.
- **An API error is not "zero instances".** Treat failed status calls as unknown, never as "nothing is running".

Total rented GPU time for the project since October 4, including every failed experiment, was about $1,446 (plus $170 to
$200 in September, some of it unrecorded); the final 1B run was about $262 of GPU time (about $270 including a failed first attempt, data preparation and probes).
