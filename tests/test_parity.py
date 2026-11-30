"""Parity check: the standalone ``bytemodel.model`` matches the research code in ``training/`` bit for bit on a small random
model (same state-dict keys, same teacher-forced logits, same samples). Set TRAIN_CODE to point at another copy."""
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN = Path(os.environ.get("TRAIN_CODE", ROOT / "training"))
if not (TRAIN / "model" / "hybrid_block.py").exists():
    pytest.skip(f"training code not found at {TRAIN}", allow_module_level=True)
sys.path[:0] = [str(TRAIN / "model"), str(TRAIN / "evaluation"), str(TRAIN / "data")]
os.environ.setdefault("BYTE_RES", "64")

import hybrid_block as HK  # noqa: E402
import t2i_core as TC  # noqa: E402

import bytemodel.model as M  # noqa: E402

MB = dict(d_global=96, n_global=2, h_global=4, d_local=32, n_local=2, h_local=2, patch=48)
CAPS = ["a red bus on a street", "two dogs in the snow"]


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    ref = HK.HybridBlock(TC.Layout(0, 8).seq, **MB).eval()
    for p in ref.parameters():
        p.data.normal_(0, 0.05)
    new = M.ByteModel(**MB).eval()
    new.load_state_dict(ref.state_dict(), strict=True)
    return ref, new


def test_forward_matches(models):
    ref, new = models
    x = torch.randint(0, 256, (2, M.SEQ - 1))
    with torch.no_grad():
        a, b = ref(x)[0], new(x)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max().item()


@pytest.mark.parametrize("cfg", [1.0, 3.0])
def test_samples_identical(models, cfg):
    ref, new = models
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    pre = TC.encode_captions(CAPS)[0]
    rows = torch.cat([pre, TC.encode_captions([""])[0][0].view(1, -1).expand(2, -1)]) if cfg != 1.0 else pre
    def pick(lg, kind):
        return torch.multinomial(torch.softmax(lg, -1), 1, generator=g1)
    img_ref, th_ref = HK.sample_blk(ref, rows, TC.Layout(0, 8), 2, cfg, pick, M.IMG)
    img_new, th_new = M.generate(new, CAPS, cfg=cfg, generator=g2)
    assert (img_ref.view(2, 64, 64, 3).numpy().astype("uint8") == img_new).all()
    assert (th_ref.view(2, 8, 8, 3).numpy().astype("uint8") == th_new).all()
