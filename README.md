# BIPO

**BIPO (Bytes In, Pixels Out) is a 1B-parameter transformer that reads a caption as raw UTF-8 bytes and writes a 64x64 image as raw RGB bytes. Tokenizer-free in the sense of MegaByte and BLT: no learned tokenizer or codebook, no text encoder, no VAE, no diffusion, and no outside pretrained weights. Inputs and outputs are raw bytes, and the global model groups image bytes into fixed 4x4 patches.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Emad-log/bipo/blob/main/notebooks/bipo_colab.ipynb) [![Weights on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20weights-emadgg%2Fbipo--1b-yellow)](https://huggingface.co/emadgg/bipo-1b)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Weights: CC BY-NC 4.0](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-lightgrey.svg)](WEIGHTS_LICENSE)

![Selected samples from BIPO-1B](assets/selected-clip.png)

<sub>Selected samples, chosen by CLIP caption-match score from 2,048 generated images (1,024 locked COCO test captions at cfg 3 and 6, seed 1234, one sample each, no re-rolls): picked from the top of the ranking (ranks 7 to 119) for visual realism and topic variety; 13 at cfg 3 and 3 at cfg 6. 64x64, shown 4x with nearest-neighbour upscaling. An uncurated grid of the first 16 test captions: [assets/uncurated-32.png](assets/uncurated-32.png).</sub>

## What it is

Every training example is one sequence of 12,610 bytes, and the model learns to predict the next byte:

```
[ caption: 128 bytes, UTF-8, left-padded ] \n [ 8x8 RGB thumbnail: 192 bytes ] \n [ 64x64 RGB image: 12,288 bytes ]
```

To draw a picture, you give it the caption bytes and it samples the rest: first a tiny 8x8 colour sketch, then the full
image in 4x4-pixel blocks. The vocabulary is just the 256 possible byte values, shared by text and pixels. There are no
pretrained parts in the model.

Under the hood it is a two-level transformer (in the spirit of [MegaByte](https://arxiv.org/abs/2305.07185)):

- a **global** transformer (2016 wide, 19 layers) with one position per caption/thumbnail byte (322 positions) and one
  position per 4x4-pixel image block (256 positions);
- a small **local** decoder (384 wide, 2 layers) that writes the 48 bytes (16 pixels x RGB) inside each block.

Image bytes are modelled in block order, so the likelihood is still exact. Classifier-free guidance (against the empty
caption) is used at sampling time.

## Quickstart

```bash
git clone https://github.com/Emad-log/bipo && cd bipo
pip install -e . && bash scripts/download_weights.sh      # 1.9 GB of weights, checksum-verified
bipo-sample "A red double decker bus driving down a city street." "A man surfing on a large wave in the ocean."
```

Images land in `samples/`. Useful flags: `--cfg 6` (follow the caption harder), `--seed N`, `--device cpu`.
Captions can be at most 128 UTF-8 bytes.

Speed (measured): on one H200, a batch of 4 images takes about 17 s after an 8 s load. On a 16-core CPU, one image
takes about 33 s in fp32 and needs about 10 GB of RAM. A free Colab T4 has not been timed yet.

In Python:

```python
import torch
from bipo import load, generate
model = load("weights/bipo-1b-ema-step1093750.safetensors", "cuda", torch.bfloat16)  # fp32 on older GPUs / CPU
images, thumbnails = generate(model, ["A plate of food with broccoli and rice."], cfg=3.0, seed=1234)
# images: uint8 numpy array, shape (1, 64, 64, 3)
```

Images depend on the seed and on which other captions share the batch.

No GPU? Use the [Colab notebook](notebooks/bipo_colab.ipynb) (free T4).

## Results

On 1,024 held-out COCO test captions, one sample each. FID is at 64x64 against 4,000 real test photos; CLIP R@1 is
32-way caption retrieval with CLIP ViT-B/32 (chance 0.031). Full protocol and every number: [EVAL.md](EVAL.md).

| model | params | images seen | FID cfg3 / cfg6 (lower is better) | CLIP R@1 cfg3 / cfg6 |
|---|---:|---:|---|---|
| **BIPO-1B** | 970M | 70M | **46.6 / 49.8** | **0.888 / 0.919** |
| earlier 400M run | 400M | 10M | 84.6 / 75.6 | 0.480 / 0.551 |
| earlier 91M run | 91M | 10M | 111.9 / 96.6 | 0.333 / 0.412 |
| GLIDE (filtered) base 64px, same scorer | 385M | n/a | 66.9 / 72.3 | 0.771 / 0.800 |
| real COCO photos | | | 39.1 (floor) | 0.902 (ceiling) |

BIPO-1B was trained for about $262 of GPU time (about $270 including storage and setup).

Please read these with the caveats:

- **About 39% of the training captions were written by a model.** The Megalith-10m captions come from the Florence-2
  captioner. The BIPO-1B network has no pretrained parts, but its training text partly does. See [DATA.md](DATA.md).
- **GLIDE is a reference, not a matched baseline.** It was trained on different data (people filtered out, while many
  COCO captions show people) and never saw COCO, while BIPO-1B saw each COCO train image about 12 times. We did not
  train a tokenized model with the same data and compute, so these numbers do not show bytes beat tokens; they show
  bytes work at this scale.
- **CLIP R@1 is saturated:** cfg 6 matches real photos on this test, so it cannot rank better models.
- **64px FID with 1,024 samples** is not comparable to published 256px COCO FID-30k.
- **One training seed, many changes at once.** Between rows, model size, architecture (the earlier runs used 12-byte
  patches), data sources and training length all changed together.

<details>
<summary>Same captions through training, and cfg 3 vs cfg 6</summary>

![Samples for the same captions at 12.5% to 100% of training](assets/progression.png)

![cfg 3 vs cfg 6](assets/cfg3-vs-cfg6.png)

</details>

## Does it copy its training data?

We searched all 23 million training images for the closest match to each of the 2,048 generated eval images, using CLIP
and pixel search, re-scored with DINOv2. As a control we did the same for the 1,024 real test photos (never trained on).

**No near-copies.** The generated images are slightly *less* similar to the training set than real unseen photos
(median best-match DINOv2 similarity 0.64 to 0.67 vs 0.69; max 0.91 vs 1.00). Below are the 16 most training-like
generated images (left of each pair) next to their closest training image (right): same kind of scene, different photo.
(The training images shown belong to their owners; their source dataset is printed under each.)

![The 16 most training-like generated images next to their nearest training images](assets/memorization-check.png)

**One overlap:** one of the 1,024 COCO test photos (from COCO val2017) has an exact duplicate among the COCO train2017
images we trained on. The effect on scores is negligible, but you should know. Details: [EVAL.md](EVAL.md#memorization-check).

## Limitations

- 64x64 only: faces, hands, small objects and text are not legible.
- Captions up to 128 bytes; short, COCO-style English descriptions work best. Counting, left/right and negation are unreliable.
- It never saw captions pairing green+bus, blue+train, white+horse or red+truck (held out on purpose).
- Sampling is sequential, byte by byte (KV-cached); much slower than a diffusion model of similar size at this resolution.
- Trained on minimally filtered web data: expect web biases and stereotypes. No safety filter is built in.
- One training run, no human evaluation, no bias evaluation. More in the [model card](MODEL_CARD.md).

## What we learned

The idea that made it work was **writing an 8x8 thumbnail before the image**: without it the model ignored the caption.
Warm-starting the caption-to-thumbnail part, and one transformer position per 4x4 block, mattered next. Things that
failed: non-autoregressive generation, coarse-to-fine orders, JPEG bytes, multi-byte prediction, lower temperature,
autoguidance, augmentations and 128px at small scale. The full list, including process mistakes: [LESSONS.md](LESSONS.md).

## Related work

BIPO builds on byte-level and pixel-level autoregressive modelling:
[PixelCNN / PixelRNN](https://arxiv.org/abs/1601.06759) and [Image GPT](https://openai.com/index/image-gpt/) (pixels as a sequence),
[Reed et al. 2017](https://arxiv.org/abs/1703.03664) (text-to-image with raw pixels and a text encoder),
[MegaByte](https://arxiv.org/abs/2305.07185) (patch-level global model + local byte decoder),
[bGPT](https://arxiv.org/abs/2402.19155) (modelling files as bytes) and
[H-Net](https://arxiv.org/abs/2507.07955) (learned byte chunking; our fixed patches beat learned chunks at small scale).
What is new here is the combination: natural captioned photos, caption bytes in and pixel bytes out, one vocabulary,
no pretrained parts in the model, at about 1B parameters.

## Repository layout

```
bipo/            standalone model + sampler (model.py) and the CLI (sample.py)
notebooks/            Colab demo
scripts/              download_weights.sh (fetches and checksums the weights)
tests/                fast model tests; parity test against the training code
eval/                 the 1,024 locked eval captions
assets/               figures used here
training/             research code that trained the model, eval scorer, memorization check (see training/README.md)
EVAL.md  MODEL_CARD.md  DATA.md  LESSONS.md
```

Run the tests with `pip install -e ".[test]" && pytest` (a few minutes on CPU; no weights needed).
Questions and problems: please open a GitHub issue.

## Citation

```bibtex
@misc{bipo2026,
  title        = {BIPO: Bytes In, Pixels Out},
  author       = {{The BIPO authors}},
  year         = {2026},
  howpublished = {\url{https://github.com/Emad-log/bipo}},
  note         = {1B-parameter byte-level autoregressive text-to-image model}
}
```

Please also cite the datasets listed in [DATA.md](DATA.md).

## License

- **Code:** MIT, see [LICENSE](LICENSE).
- **Weights:** CC BY-NC 4.0 (research and other non-commercial use, with attribution), see [WEIGHTS_LICENSE](WEIGHTS_LICENSE).
- **Training data:** third-party datasets with their own terms, including CC BY-SA 4.0 machine captions. See [DATA.md](DATA.md).
- **COCO captions** in `eval/coco_test_1024.json` and `assets/uncurated-32-captions.txt` are from COCO Captions, CC BY 4.0.
- **Figures** in `assets/` show model outputs (same terms as the weights), except the right-hand training images in
  `memorization-check.png`, which belong to their owners and are shown for research comparison.
