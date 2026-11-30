"""Shared CUB metrics: 'is a bird' rate = CLIP zero-shot argmax over 'a photo of a {c}' for the 80 COCO class names (bird is one)."""
from __future__ import annotations
import numpy as np
import os as _os
RES = int(_os.environ.get("BYTE_RES", "64"))   # 2026-10-14 image side (see t2i_core.RES)

COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
          "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
          "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
          "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
          "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
          "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]
_T = {}


def bird_rate(clip, imgs):
    key = id(clip)
    if key not in _T:
        _T[key] = clip.texts([f"a photo of a {c}" for c in COCO80])
    ie = clip.images(imgs)
    pred = (ie @ _T[key].T).argmax(1).numpy()
    bi = COCO80.index("bird")
    top = np.bincount(pred, minlength=80)
    return {"rate": float((pred == bi).mean()), "n": int(len(pred)),
            "top_other": [(COCO80[k], int(top[k])) for k in np.argsort(-top)[:4] if k != bi][:3]}



def down64(imgs):
    """2026-10-14 LIGHT copy check: (n, RES, RES, 3) or (n, RES*RES*3) uint8 -> (n, 64, 64, 3) uint8 area mean (identity at 64).
    Pixel copy distances are always taken at 64x64 (same RMSE threshold as every earlier run, 4x less GPU memory at 128)."""
    a = np.asarray(imgs); side = a.shape[1] if a.ndim == 4 else int(round((a.shape[1] / 3) ** 0.5))
    a = a.reshape(len(a), side, side, 3)
    if side == 64:
        return a
    f = side // 64
    return (a.reshape(len(a), 64, f, 64, f, 3).astype(np.float32).mean((2, 4)) + 0.5).astype(np.uint8)

def copy_check(clip, imgs, tr_e, tr_px, dev):
    """Per sample: max CLIP image cosine to any train crop + argmax; min pixel RMSE (0-255 levels) to any train crop or its h-flip + argmin."""
    import torch
    with torch.no_grad():
        e = clip.images(imgs).to(dev); cmax, carg = (e @ tr_e.T).max(1)
        x = torch.as_tensor(down64(imgs).astype(np.float32).reshape(len(imgs), -1), device=dev)
        best = torch.full((len(imgs),), 1e9, device=dev); barg = torch.zeros(len(imgs), dtype=torch.long, device=dev)
        for flip in (False, True):
            t = tr_px.view(-1, 64, 64, 3).flip(2).reshape(len(tr_px), -1) if flip else tr_px
            for b in range(0, len(t), 1024):
                d = torch.cdist(x, t[b:b + 1024]) / np.sqrt(x.shape[1])
                v, k = d.min(1); upd = v < best; best = torch.where(upd, v, best); barg = torch.where(upd, k + b, barg)
    return {"clip_max": cmax.cpu().numpy(), "clip_arg": carg.cpu().numpy(), "rmse_min": best.cpu().numpy(), "rmse_arg": barg.cpu().numpy()}


def copy_rates(c, cos=0.95, rmse=12.0):
    return {"clip_copy_rate": float((c["clip_max"] > cos).mean()), "clip_max_mean": float(c["clip_max"].mean()),
            "pixel_copy_rate": float((c["rmse_min"] < rmse).mean()), "rmse_min_mean": float(c["rmse_min"].mean()),
            "rmse_min_p5": float(np.percentile(c["rmse_min"], 5))}
