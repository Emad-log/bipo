# BIPO

A 1B-parameter model that reads a caption as raw text bytes and writes a 64x64 photo as raw RGB bytes.

<p align="center">
  <img src="assets/bipo-draws-sunset.gif" alt="BIPO-1B drawing a beach at sunset from caption bytes">
</p>

<sub>Caption bytes in, pixel bytes out: BIPO-1B drawing "A beach at sunset with waves and an orange sky." (8x8 sketch first, then 4x4 tiles).</sub>

**BIPO (Bytes In, Pixels Out).** To our knowledge, the first published model to generate natural photos from captions with raw bytes in and raw pixels out: no learned tokenizer, text encoder, VAE or codec, and no pretrained weights. A patch-level autoregressive transformer with an exact byte-level head and an 8x8 sketch prefix. Inputs and outputs are raw bytes, and the global model groups image bytes into fixed 4x4-pixel patches (48 bytes each).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Emad-log/bipo/blob/main/notebooks/bipo_colab.ipynb) [![Weights on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20weights-emadgg%2Fbipo--1b-yellow)](https://huggingface.co/emadgg/bipo-1b) [![Demo](https://img.shields.io/badge/demo-Hugging%20Face%20Space-yellow.svg)](https://huggingface.co/spaces/emadgg/bipo-demo)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Weights: CC BY-NC 4.0](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-lightgrey.svg)](WEIGHTS_LICENSE)
[![Paper (PDF)](https://img.shields.io/badge/paper-PDF-red.svg)](paper/BIPO-paper.pdf) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24901627.svg)](https://doi.org/10.5281/zenodo.24901627)

Paper: *Bytes In, Pixels Out: Text-to-Image Generation as Next-Byte Prediction* ([PDF](paper/BIPO-paper.pdf), [Zenodo](https://doi.org/10.5281/zenodo.24901627)).

![Selected samples from BIPO-1B](assets/showcase-selected.png)

<sub>Selected samples from the locked evaluation (2,048 images: 1,024 COCO test captions at cfg 3 and 6, seed 1234, one try each, no re-rolls). Picked by eye from contact sheets of all 2,048 images, for how they look and for topic variety. CLIP was not used for this selection. 64x64, shown 5x with nearest-neighbour upscaling. An uncurated grid of 32 random eval captions: [assets/uncurated-32.png](assets/uncurated-32.png).</sub>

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

No GPU? Use the [Colab notebook](notebooks/bipo_colab.ipynb) (tested on an H200 GPU; a free T4 may work but is untested), or the [live demo](https://huggingface.co/spaces/emadgg/bipo-demo).


## What this is, and what it is not

This is a 64x64 existence proof and a cost study. It shows that a from-scratch
model, reading raw caption bytes and writing raw pixel bytes, can make recognisable
photos at this size, for about $262 of GPU time on the 1B run (about $1,446 of rented GPU time for the project since October 4, plus $170 to $200 in September with some costs unrecorded). Training saw 70M
image samples from about 23M image-caption pairs (COCO, CC3M, CC12M and Megalith-10m;
COCO is 0.5% of the rows, up-weighted to 2% per epoch).

It is not a photorealistic image generator, and it is not a claim that bytes beat
image tokens or latent models. We did not run that comparison. Faces, hands, small
objects and text are not reliable at 64 pixels. About 39% of the training captions
were written by Florence-2.

## How it works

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

BIPO-1B was trained for about $262 of GPU time (about $270 including a failed first attempt, data preparation and probes). The project has used about $1,446 of rented GPU time since October 4, plus $170 to $200 in September with some costs unrecorded.

About 39% of the training captions were written by Florence-2 (the network itself has no pretrained parts). GLIDE is a reference, not a matched baseline: it was trained without people and, by its authors' account, not on COCO, while BIPO-1B saw each COCO train image about 12 times. These numbers do not show that bytes beat tokens. CLIP R@1 is saturated at cfg 6, 64px FID with 1,024 samples is not comparable to published FID-30k, and there was one training seed.

<details>
<summary>Same captions through training, and cfg 3 vs cfg 6</summary>

![Samples for the same captions at 12.5% to 100% of training](assets/progression.png)

![cfg 3 vs cfg 6](assets/cfg3-vs-cfg6.png)

</details>

## Limitations

- 64x64 only: faces, hands, small objects and text are not legible.
- Captions up to 128 bytes; short, COCO-style English descriptions work best. Counting, left/right and negation are unreliable.
- It never saw captions pairing green+bus, blue+train, white+horse or red+truck (held out on purpose).
- Sampling is sequential, byte by byte (KV-cached).
- Trained on minimally filtered web data: expect web biases and stereotypes. No safety filter is built in.
- One training run, no human evaluation, no bias evaluation. More in the [model card](MODEL_CARD.md).

None of the 2,048 generated evaluation images is a near-copy of a training image (search of all 23M training images; details in [EVAL.md](EVAL.md#memorization-check)).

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
To our knowledge, this is the first published model to generate natural photos
from captions with raw bytes in and raw pixels out. The closest prior work is EvaByte
(JPEG file bytes, no generation metric) and PixelBytes / pixl (palette sprites at small
scale), which differ in the ways that matter for that claim.

## Repository layout

```
bipo/                 standalone model + sampler (model.py) and the CLI (sample.py)
notebooks/            Colab demo
scripts/              download_weights.sh (fetches and checksums the weights)
tests/                fast model tests; parity test against the training code
eval/                 the 1,024 locked eval captions
assets/               figures used here
training/             research code that trained the model, eval scorer, memorization check (see training/README.md)
EVAL.md  MODEL_CARD.md  DATA.md  LESSONS.md
paper/                the paper PDF (BIPO-paper.pdf)
```

Run the tests with `pip install -e ".[test]" && pytest` (a few minutes on CPU; no weights needed).
Questions and problems: please open a GitHub issue.

## Citation

```bibtex
@misc{ghasemy2026bipo,
  title={Bytes In, Pixels Out: Text-to-Image Generation as Next-Byte Prediction},
  author={Ghasemy, Emad},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.24901627},
  url={https://doi.org/10.5281/zenodo.24901627}
}
```

Please also cite the datasets listed in [DATA.md](DATA.md).

## License

- **Code:** MIT, see [LICENSE](LICENSE).
- **Weights:** CC BY-NC 4.0 (research and other non-commercial use, with attribution), see [WEIGHTS_LICENSE](WEIGHTS_LICENSE).
- **Training data:** third-party datasets with their own terms, including CC BY-SA 4.0 machine captions. See [DATA.md](DATA.md).
- **COCO captions** in `eval/coco_test_1024.json` and `assets/uncurated-32-captions.txt` are from COCO Captions, CC BY 4.0.
- **Figures** in `assets/` show model outputs (same terms as the weights). The comparison photos in `memorization-check.png` (linked from [EVAL.md](EVAL.md#memorization-check)) belong to their owners.
