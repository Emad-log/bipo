# Training code (research snapshot)

This folder is the research code that trained the released 1B model, with unused experiments removed. It is **not** a
polished training library: it grew over two months of experiments, uses environment variables heavily, and expects a
multi-GPU Linux machine with large local disks. The comments are the original working notes (dates, design names like
"D" or "M", references to pre-registered rules); they were trimmed but not rewritten. It is here so the run can be
inspected and, with real effort, reproduced. For inference you only need [`bytemodel/`](../bytemodel).

`tests/test_parity.py` checks that the standalone `bytemodel/model.py` and `model/hybrid_block.py` here give the same
logits (to 1e-5) and identical samples. Extra packages for training and evaluation: [`requirements.txt`](requirements.txt).

## Layout

| path | what it is |
|---|---|
| `bigrun/run_bigrun.sh` | the pipeline: data prep -> caption-to-thumbnail front -> gates -> warm start -> training -> sampling. Every stage is resumable and skips finished work. |
| `bigrun/launch_bigrun.sh`, `bigrun/trainpy.sh` | start the pipeline detached; run one trainer on N local GPUs (torchrun / DDP) |
| `bigrun/bigrun.env.example` | the settings of the released 1B run (fill in paths and the cost cap) |
| `bigrun/spend.py`, `bigrun/bigrun_cost.py`, `bigrun/reproj.py` | spend cap and cost projection (stop cleanly at a dollar budget) |
| `bigrun/ckpt_sync.sh` | optional off-machine checkpoint sync to a URI you set |
| `bigrun/bench_rules.py`, `bigrun/parity_verdict.py` | pre-registered pass/fail rules used before launching |
| `model/hybrid_block.py` | **the released architecture** (`HybridBlock`, arch `hybblk`) and its block-order sampler |
| `model/train_hn.py` | the trainer used for the 1B run (global + local model, EMA, evals) |
| `model/hn_warm.py`, `model/warm_hybrid_scratch.py` | build the warm start: copy the trained caption-to-thumbnail front into the full model |
| `model/prep_web.py` | packs COCO + web datasets (CC3M, CC12M, Megalith-10m, ...) into one 72x72 store, with dedup against COCO val |
| `model/t2i_core.py` | byte stream layout and caption encoding |
| `model/*` (rest) | shared modules (flat byte transformer, MegaByte-style patching, DDP and checkpoint helpers, earlier trainers the pipeline still imports) |
| `data/coco64.py` | COCO 2017 -> 72x72 store + fixed splits (train / held-out colour+object pairs / val monitor / 4,000-image test) |
| `data/thumbdiag_pack.py` | data for the caption-to-thumbnail front |
| `evaluation/score_point.py`, `evaluation/fid64.py` | the locked eval: CLIP R@1 + FID at 64px (see [EVAL.md](../EVAL.md)) |
| `evaluation/sample_released.py` | samples the locked eval set with the released weights |
| `evaluation/mem_check.py` | the memorization check (nearest neighbours over the whole training set) |
| `evaluation/*` (rest) | helpers the scorer and trainers import |

## The 1B run, in short

The pipeline was run once, on one 8-GPU machine. Its settings are in
[`bigrun/bigrun.env.example`](bigrun/bigrun.env.example): copy it, fill in the paths, `BR_RATE` and `MAX_USD` (the
pipeline refuses a full run without a spend cap), and either set `CKPT_URI` or `BR_NO_CKPT_SYNC=1`. Then:

```bash
cp bigrun/bigrun.env.example bigrun/bigrun.env   # edit it
bash bigrun/launch_bigrun.sh bigrun/bigrun.env   # resumable; settings come only from the env file
```

On the original run, the web data was packed once on a separate CPU machine into a prestaged store; packing on the GPU
machine works too but leaves the GPUs idle for hours. The run itself was not re-executed from this cleaned copy.

Expect roughly 2 days on 8 H200-class GPUs, about 1 TB of local disk for the packed data, and lots of host RAM if you keep
the store in memory (`BR_HOST_STORE=1`). The data download alone is large (CC12M and Megalith-10m are each about 10M images).
