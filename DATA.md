# Training data and attribution

The released BIPO-1B weights were trained from scratch (no pretrained components in the network) on 22,959,181 image-caption pairs from four
public sources. The model saw about 70 million images in total (about 3 passes over the data).

| source | training rows | images | captions | terms |
|---|---:|---|---|---|
| [COCO 2017](https://cocodataset.org) train split | 116,991 (upweighted to 2% of each epoch, ~12 passes) | Flickr photos under their own (mostly Creative Commons) licenses | human-written (COCO Captions) | annotations [CC BY 4.0](https://cocodataset.org/#termsofuse); images subject to Flickr terms and each photo's license |
| [Conceptual Captions (CC3M)](https://github.com/google-research-datasets/conceptual-captions), via the [pixparse/cc3m-wds](https://huggingface.co/datasets/pixparse/cc3m-wds) mirror | 2,903,974 | web images, owned by their respective owners | cleaned web alt-text | "may be freely used for any purpose", acknowledgement of Google LLC appreciated |
| [Conceptual 12M (CC12M)](https://github.com/google-research-datasets/conceptual-12m), via [pixparse/cc12m-wds](https://huggingface.co/datasets/pixparse/cc12m-wds) | 10,964,602 | web images, owned by their respective owners | web alt-text | same as CC3M |
| [Megalith-10m](https://huggingface.co/datasets/madebyollin/megalith-10m), images via [drawthingsai/megalith-10m](https://huggingface.co/datasets/drawthingsai/megalith-10m) | 8,973,614 | Flickr photos flagged CC0, Public Domain Mark, "no known copyright restrictions" or US Government Work | **machine-written**: the `caption_florence2_short` column of [CaptionEmporium/flickr-megalith-10m-internvl2-multi-caption](https://huggingface.co/datasets/CaptionEmporium/flickr-megalith-10m-internvl2-multi-caption), produced by the Florence-2 captioning model | captions **CC BY-SA 4.0** |

Per web source, 1,024 more rows were held out for validation and are not counted above.

## How the data was processed

- **Images:** resized (short side to 72 px) and center-cropped to a 72x72 store. Training takes a random 64x64 crop and a
  random horizontal flip, except that images whose caption mentions left or right are never flipped.
- **Captions:** whitespace-normalised. Captions longer than 128 UTF-8 bytes were **truncated** at the last space before
  byte 128. This affected 47,132 CC3M captions (2%), 2,974,609 CC12M captions (27%) and 5,439,361 Megalith captions
  (61%), so many training captions end mid-sentence. 395,924 Megalith images without a caption were skipped.
- **Held-out attribute pairs:** every image whose caption pairs *green + bus*, *blue + train*, *white + horse* or
  *red + truck* was removed from training (1,296 COCO images and 27,026 web images), to test generalisation to unseen
  colour-object combinations. The model never saw these pairs during training.
- **Test hygiene:** web rows whose caption exactly matched a COCO val2017 caption were removed (159), as were web images
  that were strict near-duplicates of a COCO val2017 photo (dHash distance <= 6 and 16x16 mean abs. difference <= 10:
  9 from CC3M, 36 from CC12M, 40 from Megalith). COCO train itself was not checked against COCO val: the memorization
  check later found **one** of the 1,024 eval photos duplicated in COCO train (see [EVAL.md](EVAL.md#memorization-check)).
- **Content filtering:** none beyond what each source already did.

## Things to know

- **About 39% of training captions were written by a model, not a person.** The Megalith-10m captions come from
  Florence-2. The BIPO-1B network itself contains no pretrained parts, but a pretrained captioner shaped part of its
  training text. Any claim of "no pretrained components" applies to the model, not to the data pipeline.
- **Share-alike caveat.** The Megalith captions are licensed CC BY-SA 4.0. Whether model weights trained on CC BY-SA text are
  an "adapted work" that must carry a share-alike license is an open legal question. We release the weights under
  CC BY-NC 4.0 (see [WEIGHTS_LICENSE](WEIGHTS_LICENSE)); if you plan any use beyond research, get your own legal advice.
  This is not legal advice.
- **Image rights.** The datasets distribute links or mirrors of images owned by third parties. Megalith-10m was collected
  to contain only public-domain-style photos, but its maintainers recommend your own checks before serious use.
- **Web content.** Web data contains people, brands, text and stereotypes.

## Citations for the data

```bibtex
@inproceedings{lin2014coco,
  title     = {Microsoft {COCO}: Common Objects in Context},
  author    = {Lin, Tsung-Yi and Maire, Michael and Belongie, Serge and Hays, James and Perona, Pietro and Ramanan, Deva and Doll{\'a}r, Piotr and Zitnick, C. Lawrence},
  booktitle = {ECCV},
  year      = {2014}
}
@inproceedings{sharma2018conceptual,
  title     = {Conceptual Captions: A Cleaned, Hypernymed, Image Alt-text Dataset For Automatic Image Captioning},
  author    = {Sharma, Piyush and Ding, Nan and Goodman, Sebastian and Soricut, Radu},
  booktitle = {ACL},
  year      = {2018}
}
@inproceedings{changpinyo2021cc12m,
  title     = {Conceptual 12{M}: Pushing Web-Scale Image-Text Pre-Training To Recognize Long-Tail Visual Concepts},
  author    = {Changpinyo, Soravit and Sharma, Piyush and Ding, Nan and Soricut, Radu},
  booktitle = {CVPR},
  year      = {2021}
}
@inproceedings{xiao2024florence2,
  title     = {Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks},
  author    = {Xiao, Bin and Wu, Haiping and Xu, Weijian and Dai, Xiyang and Hu, Houdong and Lu, Yumao and Zeng, Michael and Liu, Ce and Yuan, Lu},
  booktitle = {CVPR},
  year      = {2024}
}
```

Megalith-10m and the CaptionEmporium caption set are Hugging Face datasets without a paper; please link them as above.
