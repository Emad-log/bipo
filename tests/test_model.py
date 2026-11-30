"""Fast checks of the standalone model on a tiny random configuration (no weights needed; about a minute on CPU)."""
import numpy as np
import pytest
import torch

import bytemodel.model as M

TINY = dict(d_global=96, n_global=2, h_global=4, d_local=32, n_local=2, h_local=2, patch=48)


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return M.ByteModel(**TINY).eval()


def test_stream_layout():
    assert (M.NF, M.IMG, M.SEQ) == (322, 12288, 12610)


def test_block_perm_is_a_permutation():
    p = M.block_perm()
    assert torch.equal(torch.sort(p).values, torch.arange(M.IMG))
    # the first 48 bytes in block order are the top-left 4x4 pixels
    first = {(int(i) // 3 // M.RES, int(i) // 3 % M.RES) for i in p[:48]}
    assert first == {(y, x) for y in range(4) for x in range(4)}


def test_encode_captions():
    row = M.encode_captions(["ab"])[0]
    assert row.shape == (M.PREFIX,)
    assert row[:-3].eq(M.PAD).all() and row[-3:].tolist() == [ord("a"), ord("b"), M.SEP]
    with pytest.raises(ValueError):
        M.encode_captions(["x" * 129])
    with pytest.raises(ValueError):
        M.encode_captions(["two\nlines"])


def test_forward_shape(tiny):
    x = torch.randint(0, 256, (1, M.SEQ - 1))
    with torch.no_grad():
        assert tiny(x).shape == (1, M.SEQ - 1, 256)


def test_generate_shapes_and_determinism(tiny):
    a, ta = M.generate(tiny, ["a red bus", "two dogs"], cfg=3.0, seed=3)
    b, tb = M.generate(tiny, ["a red bus", "two dogs"], cfg=3.0, seed=3)
    assert a.shape == (2, 64, 64, 3) and ta.shape == (2, 8, 8, 3) and a.dtype == np.uint8
    assert (a == b).all() and (ta == tb).all()


@pytest.mark.parametrize("cfg", [1.0, 3.0])
def test_sampler_matches_teacher_forcing(tiny, monkeypatch, cfg):
    """Every distribution the KV-cached sampler draws from must equal the one the full forward pass gives at that position
    (conditional and unconditional rows, combined with the same guidance formula)."""
    seen = []
    real = torch.multinomial

    def spy(probs, n, generator=None):
        seen.append(probs.detach().clone())
        return real(probs, n, generator=generator)

    monkeypatch.setattr(torch, "multinomial", spy)
    caps = ["a cat", "two red buses"]
    img, th = M.generate(tiny, caps, cfg=cfg, seed=0)
    monkeypatch.setattr(torch, "multinomial", real)
    assert len(seen) == M.THUMB + M.IMG

    B = len(caps)
    pre = M.encode_captions(caps)
    body = torch.cat([torch.from_numpy(th.reshape(B, -1)).long(), torch.full((B, 1), M.SEP),
                      torch.from_numpy(img.reshape(B, -1)).long()], 1)
    streams = torch.cat([pre, body], 1)
    if cfg != 1.0:   # unconditional rows: same sampled bytes after the empty caption
        streams = torch.cat([streams, torch.cat([M.encode_captions([""]).expand(B, -1), body], 1)])
    with torch.no_grad():
        lg = tiny(streams[:, :-1]).float()
    lg = lg[B:] + cfg * (lg[:B] - lg[B:]) if cfg != 1.0 else lg
    probs = torch.softmax(lg, -1)
    # sampling order: thumbnail bytes, then image bytes in 4x4-block order; logits row t predicts stream byte t + 1
    order = list(range(M.PREFIX, M.PREFIX + M.THUMB)) + (M.NF + M.block_perm()).tolist()
    for k, pos in enumerate(order):
        assert torch.allclose(seen[k], probs[:, pos - 1], atol=1e-5), (k, pos)
