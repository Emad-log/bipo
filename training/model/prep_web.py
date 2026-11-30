#!/usr/bin/env python3
"""COCO + any pre-downloaded image-caption sources -> ONE COCO-format 72x72 store (2026-11-24).
Runs on the training machine. Default sources = the 1B plan: pixparse/cc3m-wds (576 shards, 2,905,954 samples)
+ pixparse/cc12m-wds (2,176 shards, 10,968,539): public, ungated HF webdatasets of ALREADY-DOWNLOADED images, so nothing is scraped.
Any other source is one JSON spec (--sources: preset names from PRESETS, a JSON list, or a .json file), e.g.
  {"name": "blip3o_long", "format": "wds", "hf": "BLIP3o/BLIP3o-Pretrain-Long-Caption", "glob": "*.tar", "per_shard": 12000,
   "caption": ["txt"]}
  {"name": "commoncat", "format": "parquet", "hf": "common-canvas/commoncatalog-cc-by", "glob": "**.parquet",
   "image": "jpg", "caption": ["blip2_caption", "caption"]}
  {"name": "megalith", "format": "wds", "hf": "drawthingsai/megalith-10m", "glob": "*.tar", "per_shard": 10400, "caption": ["map"],
   "map_key": "txt", "caption_map": {"hf": "CaptionEmporium/flickr-megalith-10m-internvl2-multi-caption", "glob": "train/*.parquet",
   "key": "url_source", "value": "caption_florence2_short"}}
Spec keys: name ([a-z0-9_]+; the held-out split is "<name>_val"), format wds|parquet, shard URLs from ONE of: "url" (a template with
{:04d}) + "shards", "list" (a file / URL with one shard URL per line), "hf" + "glob" (resolved via the public HF tree API, sorted,
first "shards" if given; "exclude" = file-name globs to drop); slot sizes from "info" (a wds _info.json with splits.train.shard_lengths), the parquet footer (an HTTP
range read, no download), or "per_shard" (upper bound; overflow rows are counted and dropped); "caption": ordered candidates, first
usable wins: wds = a member extension ("txt") or "json:FIELD"; parquet = a column; "map" = look up "map_key" (wds "txt" /
"json:FIELD" / "key", parquet a column) in "caption_map" (parquet files -> one sqlite table in --tmp, built once); "image": wds
extensions (default jpg/jpeg/png/webp) or the parquet column (HF Image struct {bytes} or raw binary; default "jpg" then "image");
optional "long_captions" (overrides --long-captions for this source), "shards" (cap). URL-only datasets (DataComp, COYO,
Recap-DataComp, PD12M, LAION) use format "urls": each shard is a metadata parquet ("url_col", default "url", + caption columns);
the packer applies the caption rules FIRST, then fetches only the surviving URLs with a thread pool ("threads" 32, "timeout" 10 s,
one GET, no retries) straight into the same pipeline (no image files on disk; dead links counted as dead_url; "rows_per_shard" caps
how many rows of each parquet are used). img2dataset output tars also work, as a "wds" source with "list" = file:// URLs.
Per image: the SAME pipeline as data/coco64.py / prep_cc3m.py (JPEG draft decode, Lanczos short side 72, center crop 72, uint8 RGB);
captions: the SAME rule (coco64.clean_caption: whitespace-normalised, <= 128 UTF-8 bytes, no NUL/newline, else DROPPED unless
truncate), the SAME hidden colour+object filter, noflip = caption says left/right. Val / val_monitor / test / hidden stay COCO's, so
the locked eval (1024 test captions, FID vs 4000 test images) is identical to c3's and M's.
Leakage guard: a web row is DROPPED if (a) its normalised caption equals any of the 25k COCO val2017 captions, or (b) its image is a
near-duplicate of any of the 5,000 COCO val2017 images: 64-bit dHash Hamming <= --dup-bits (6) AND 16x16 RGB thumbnail MAE <=
--dup-mae (10/255). Counts per reason and source go to the manifest.
Layout (no second copy of the store): train72.npy is preallocated SPARSE with one fixed slot range per shard; each worker streams its
wds shard straight from HTTPS into tarfile (no temp tar; a parquet shard is downloaded to --tmp, read by row group, deleted), writes
kept rows into its slot, then a small done-json (captions, noflip, stats, sha256 of the written block). Unused slot rows are holes
(zeros, no disk) in NO split. Rows: [0, n_coco) = COCO train72, then each source's shards in --sources order. splits.npz: train =
COCO train + every kept web row except the held-out rows; "<name>_val" = the last --val-rows kept rows of each source; "cc3m_val"
(the trainer's web-val monitor) is CC3M's, or the FIRST source's if there is no cc3m source (manifest mix.web_val_alias).
Resumable: re-running skips every shard with a done-json. Shards that fail 3 passes are skipped; > --max-failed-frac -> PREP_FAIL.
  python model/prep_web.py --coco COCO --out MIX --tmp TMP [--cc3m-shards 576] [--cc12m-shards 2176] [--sources SPEC] [--workers N]
Smoke hooks: CC3M_URL / CC12M_URL (file:// templates with {:04d}), CC3M_INFO / CC12M_INFO (a local _info.json), --max-per-shard,
HF_TREE_URL (a template for the tree API), file:// everywhere."""
from __future__ import annotations
import argparse, fnmatch, hashlib, io, json, os, re, sqlite3, subprocess, sys, tarfile, time, urllib.request
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
import coco64 as C  # noqa: E402
HF = "https://huggingface.co/datasets/pixparse/{}-wds/resolve/main/"
SRC = {   # legacy names (kept: the 1B run's defaults and the smoke hooks)
    "cc3m": (os.environ.get("CC3M_URL", HF.format("cc3m") + "cc3m-train-{:04d}.tar"), os.environ.get("CC3M_INFO", HF.format("cc3m") + "_info.json")),
    "cc12m": (os.environ.get("CC12M_URL", HF.format("cc12m") + "cc12m-train-{:04d}.tar"), os.environ.get("CC12M_INFO", HF.format("cc12m") + "_info.json")),
}
PRESETS = {   # public, ungated, images INSIDE the files (no URL scraping)
    "cc3m": {"format": "wds", "url": SRC["cc3m"][0], "info": SRC["cc3m"][1], "shards": 576, "caption": ["txt"]},
    "cc12m": {"format": "wds", "url": SRC["cc12m"][0], "info": SRC["cc12m"][1], "shards": 2176, "caption": ["txt"]},
    "blip3o_long": {"format": "wds", "hf": "BLIP3o/BLIP3o-Pretrain-Long-Caption", "glob": "*.tar", "per_shard": 16000, "caption": ["txt"],
                    "long_captions": "truncate"},     # 27M (SA-1B + CC12M re-captioned + JourneyDB), Qwen2.5-VL ~120-token captions
    "blip3o_short": {"format": "wds", "hf": "BLIP3o/BLIP3o-Pretrain-Short-Caption", "glob": "*.tar", "per_shard": 6000, "caption": ["txt"]},
    # BLIP3o long WITHOUT its CC12M part (webdataset_shard_*: CC12M images re-captioned = duplicates of cc12m): SA-1B + JourneyDB only
    "blip3o_long_nocc": {"format": "wds", "hf": "BLIP3o/BLIP3o-Pretrain-Long-Caption", "glob": "*.tar", "exclude": ["webdataset_shard_*"], "per_shard": 16000,
                         "caption": ["txt"], "long_captions": "truncate"},
    "megalith": {"format": "wds", "hf": "drawthingsai/megalith-10m", "glob": "*.tar", "per_shard": 10400, "caption": ["map"], "map_key": "txt",
                 "caption_map": {"hf": "CaptionEmporium/flickr-megalith-10m-internvl2-multi-caption", "glob": "train/*.parquet",
                                 "key": "url_source", "value": "caption_florence2_short"}},   # tar .txt = the Flickr page URL, not a caption
    # URL-only (fetched by the packer, format "urls"; dead-link rates measured 2026-11-24 on 150 random rows each)
    "pd12m": {"format": "urls", "hf": "Spawning/PD12M", "glob": "metadata/*.parquet", "url_col": "url", "caption": ["caption"]},  # 0.7% dead
    # ~46% dead (the DataComp-1B pool). 230 of 4,627 parquets (~203k rows each) = ~47M URLs -> ~25M images: the 67M mix's share
    "recap_datacomp": {"format": "urls", "hf": "UCSC-VLAA/Recap-DataComp-1B", "glob": "data/train_data/*.parquet", "shards": 230,
                       "url_col": "url", "caption": ["re_caption", "org_caption"], "long_captions": "truncate"},
    "commoncat_by": {"format": "parquet", "hf": "common-canvas/commoncatalog-cc-by", "glob": "**.parquet", "image": "jpg",
                     "caption": ["blip2_caption", "caption"]},   # 14.6M, but 21.5 TB of full-size JPEGs
}
NAME_RE = re.compile(r"^[a-z0-9_]+$")
NORM_RE = re.compile(r"[^a-z0-9 ]+")
_G = {}


def norm_cap(c):
    return " ".join(NORM_RE.sub(" ", str(c).lower()).split())


def dhash(a72):
    """(72,72,3) uint8 -> uint64 dHash (9x8 grayscale, horizontal gradient sign)."""
    from PIL import Image
    g = np.asarray(Image.fromarray(np.ascontiguousarray(a72)).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).reshape(-1)
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def thumb16(a72):
    from PIL import Image
    return np.asarray(Image.fromarray(np.ascontiguousarray(a72)).resize((16, 16), Image.BILINEAR), dtype=np.int16)


def popcount64(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    b = x.view(np.uint8).reshape(x.shape + (8,))
    return np.unpackbits(b, axis=-1).sum(-1)


def is_val_dup(a72, h):
    """near-duplicate of a COCO val2017 image? dHash candidates then the 16x16 thumbnail MAE confirms."""
    vh, vt, bits, mae = _G["vh"], _G["vt"], _G["dup_bits"], _G["dup_mae"]
    cand = np.flatnonzero(popcount64(vh ^ h) <= bits)
    if not len(cand):
        return False
    t = thumb16(a72)
    return bool((np.abs(vt[cand] - t[None]).mean(axis=(1, 2, 3)) <= mae).any())


def trunc_caption(txt):
    """--long-captions truncate: whitespace-normalise, cut to <= 128 UTF-8 bytes at the last space (no partial word / character)."""
    c = " ".join(str(txt).split())
    if not c or "\x00" in c:
        return None
    b = c.encode("utf-8")
    if len(b) <= C.CAP_MAX:
        return c
    cut = b[:C.CAP_MAX + 1].rsplit(b" ", 1)[0] if b" " in b[:C.CAP_MAX + 1] else b[:C.CAP_MAX]
    return C.clean_caption(cut.decode("utf-8", "ignore").strip())




def fetch(url, timeout=120):
    if url.startswith(("http://", "https://")):
        return subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "3", url], capture_output=True, timeout=timeout, check=True).stdout
    return Path(url.replace("file://", "")).read_bytes()


def hf_files(repo, pattern):
    """public HF tree API (read-only, paginated) -> sorted resolve URLs of the files matching the glob."""
    tmpl = os.environ.get("HF_TREE_URL", "https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true")
    url, out = tmpl.format(repo=repo), []
    while url:
        if url.startswith("file://"):
            out += json.loads(Path(url[7:]).read_text()); url = None; continue
        for t in range(5):   # the HF API rate-limits / blips: back off instead of failing the whole prep
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    out += json.load(r); m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", "") or "")
                break
            except Exception:  # noqa: BLE001
                if t == 4:
                    raise
                time.sleep(10 * (t + 1))
        url = m.group(1) if m else None
    base = os.environ.get("HF_RESOLVE_URL", "https://huggingface.co/datasets/{repo}/resolve/main/{path}")
    paths = sorted(x["path"] for x in out if x.get("type", "file") == "file" and fnmatch.fnmatch(x["path"], pattern))
    return [base.format(repo=repo, path=p) for p in paths]


def shard_urls(spec):
    if "url" in spec:
        urls = [spec["url"].format(i) for i in range(int(spec["shards"]))]
    elif "list" in spec:
        urls = [l.strip() for l in fetch(spec["list"]).decode().splitlines() if l.strip() and not l.startswith("#")]
    elif "hf" in spec:
        urls = hf_files(spec["hf"], spec.get("glob", "*.tar"))
        urls = [u for u in urls if not any(fnmatch.fnmatch(u.rsplit("/", 1)[-1], x) for x in spec.get("exclude", []))]
    else:
        raise SystemExit(f"PREP_FAIL source {spec['name']}: needs url+shards, list, or hf+glob")
    n = spec.get("shards")
    if n is not None and int(n) > len(urls):
        raise SystemExit(f"PREP_FAIL {spec['name']}: asked for {n} shards, the dataset lists {len(urls)}")
    return urls[:int(n)] if n is not None else urls


def parquet_rows(url):
    """row count from the parquet footer only (two HTTP range reads, no download)."""
    import pyarrow as pa, pyarrow.parquet as pq
    if url.startswith(("http://", "https://")):
        rng = lambda r: subprocess.run(["curl", "-sfL", "--retry", "5", "-r", r, url], capture_output=True, timeout=120, check=True).stdout
        n = int.from_bytes(rng("-8")[:4], "little"); tail = rng(f"-{n + 8}")
        return pq.read_metadata(pa.BufferReader(b"PAR1" + tail)).num_rows
    return pq.read_metadata(url.replace("file://", "")).num_rows


def slot_caps(spec, urls, max_per_shard):
    n = len(urls)
    if spec.get("info"):
        try:
            L = json.loads(fetch(spec["info"]))["splits"]["train"]["shard_lengths"][:n]
        except Exception as e:  # noqa: BLE001
            if not (max_per_shard or spec.get("per_shard")):
                raise SystemExit(f"PREP_FAIL cannot read {spec['name']} shard lengths ({e}); pass --max-per-shard")
            L = [max_per_shard or spec["per_shard"]] * n
        if len(L) < n:
            raise SystemExit(f"PREP_FAIL {spec['name']}: asked for {n} shards, the dataset lists {len(L)}")
    elif spec["format"] in ("parquet", "urls") and not max_per_shard:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(32) as ex:   # footers only (2 range reads each): 4,628 Recap-DataComp files ~1 min, not ~25 serial
            L = list(ex.map(parquet_rows, urls))
        if spec.get("rows_per_shard"):
            L = [min(x, int(spec["rows_per_shard"])) for x in L]
    elif max_per_shard or spec.get("per_shard"):
        L = [max_per_shard or int(spec["per_shard"])] * n
    else:
        raise SystemExit(f"PREP_FAIL {spec['name']}: wds without info needs per_shard (or --max-per-shard)")
    return [int(x * 1.02) + 8 for x in L]


def build_caption_map(spec, tmp):
    """caption_map parquet files -> tmp/capmap-<name>.sqlite (key TEXT PRIMARY KEY, cap TEXT); built once, then read-only."""
    cm = spec["caption_map"]; db = Path(tmp) / f"capmap-{spec['name']}.sqlite"
    if db.exists():
        return str(db)
    import pyarrow.parquet as pq
    urls = shard_urls(dict(cm, name=spec["name"] + "_map", format="parquet")) if ("hf" in cm or "list" in cm or "url" in cm) else cm["files"]
    part = db.with_suffix(".part"); part.unlink(missing_ok=True); con = sqlite3.connect(part)
    con.execute("CREATE TABLE m (k TEXT PRIMARY KEY, v TEXT)"); n = 0
    for u in urls:
        f = Path(tmp) / f"capmap-{spec['name']}.dl.parquet"
        if u.startswith(("http://", "https://")):
            subprocess.run(["curl", "-sfL", "--retry", "5", "-o", str(f), u], check=True, timeout=3600); src = f
        else:
            src = u.replace("file://", "")
        for b in pq.ParquetFile(src).iter_batches(columns=[cm["key"], cm["value"]], batch_size=65536):
            d = b.to_pydict(); rows = [(str(k), v) for k, v in zip(d[cm["key"]], d[cm["value"]]) if k is not None and v]
            con.executemany("INSERT OR IGNORE INTO m VALUES (?, ?)", rows); n += len(rows)
        con.commit(); f.unlink(missing_ok=True)
    con.close(); os.replace(part, db)
    print(f"PREP caption map {spec['name']}: {n} rows from {len(urls)} files", flush=True)
    return str(db)


def _init(store, val_npz, dup_bits, dup_mae, val_caps_json, long_mode="drop", specs=None):
    z = np.load(val_npz)
    _G.update(long_mode=long_mode, store=store, vh=z["dhash"], vt=z["thumb16"].astype(np.int16), dup_bits=dup_bits, dup_mae=dup_mae,
              vcaps=set(json.loads(Path(val_caps_json).read_text())), specs=specs or {}, maps={})


IMG_EXT = ("jpg", "jpeg", "png", "webp")


def _map_lookup(spec, key):
    m = _G["maps"].get(spec["name"])
    if m is None:
        m = _G["maps"][spec["name"]] = sqlite3.connect(f"file:{spec['_map_db']}?mode=ro", uri=True)
    r = m.execute("SELECT v FROM m WHERE k = ?", (str(key).strip(),)).fetchone()
    return r[0] if r else None


def _pick_caption(spec, get):
    """first usable caption candidate; get(field) returns a str or None. 'map' looks up map_key in the caption map."""
    for c in spec.get("caption", ["txt"]):
        v = _map_lookup(spec, get(spec.get("map_key", "txt"))) if c == "map" else get(c)
        if v is not None and str(v).strip():
            return str(v)
    return None


def samples(fileobj, spec=None):
    """webdataset tar stream -> (key, image bytes, caption str or None) in order (a sample's members are adjacent; it is complete at
    the first member of the NEXT key, or at the end of the stream)."""
    spec = spec or {"caption": ["txt"]}; iext = tuple(spec.get("image_ext", IMG_EXT)); cur_k, cur = None, {}

    def emit(k, d):
        img = next((d[e] for e in iext if e in d), None)
        if img is None:
            return None
        js = None

        def get(f):
            nonlocal js
            if f == "key":
                return k
            if f.startswith("json:"):
                if js is None:
                    try:
                        js = json.loads(d.get("json", b"{}").decode("utf-8", "ignore"))
                    except Exception:  # noqa: BLE001
                        js = {}
                v = js.get(f[5:]); return None if v is None else str(v)
            return d[f].decode("utf-8", "ignore") if f in d else None
        return k, img, _pick_caption(spec, get)
    with tarfile.open(fileobj=fileobj, mode="r|*") as t:
        for m in t:
            if not m.isfile() or "." not in m.name.rsplit("/", 1)[-1]:
                continue
            k, ext = m.name.split("/")[-1].split(".", 1)[0], m.name.rsplit(".", 1)[1].lower()
            k = m.name[:len(m.name) - len(m.name.split("/")[-1])] + k
            if k != cur_k and cur:
                r = emit(cur_k, cur)
                if r:
                    yield r
                cur = {}
            cur_k = k; cur[ext] = t.extractfile(m).read()
        if cur:
            r = emit(cur_k, cur)
            if r:
                yield r


def parquet_samples(path, spec):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path); names = set(pf.schema_arrow.names)
    icol = spec.get("image") or next((c for c in ("jpg", "image", "img") if c in names), None)
    if icol not in names:
        raise ValueError(f"{spec['name']}: image column {icol!r} not in {sorted(names)[:12]}")
    ccols = [c for c in spec.get("caption", []) if c in names]
    mk = spec.get("map_key") if "map" in spec.get("caption", []) else None
    cols = [icol] + ccols + ([mk] if mk and mk in names and mk not in ccols else [])
    for b in pf.iter_batches(columns=cols, batch_size=512):
        d = b.to_pydict()
        for q in range(b.num_rows):
            im = d[icol][q]
            im = im.get("bytes") if isinstance(im, dict) else im
            if not im:
                continue
            yield str(q), im, _pick_caption(spec, lambda f: None if f not in d or d[f][q] is None else str(d[f][q]))


def caption_verdict(txt, long_mode):
    """-> (caption, drop reason or None, truncated 0/1): the SAME caption rules for every format (clean / truncate, hidden pair, val)."""
    if txt is None:
        return None, "no_caption", 0
    c = C.clean_caption(txt); tr = 0
    if c is None and long_mode == "truncate":
        c = trunc_caption(txt); tr = int(c is not None)
    if c is None:
        return None, "cap_long_or_bad", 0
    lc = c.lower()
    if any(r.search(lc) for _, _, r in C.HIDDEN_RE):
        return None, "hidden_pair", tr
    if norm_cap(c) in _G["vcaps"]:
        return None, "val_caption", tr
    return c, None, tr


def _public_host(host):
    """dataset URLs are untrusted: never fetch loopback / private / link-local (cloud metadata) addresses (PREP_ALLOW_PRIVATE=1: tests)."""
    import ipaddress, socket
    if os.environ.get("PREP_ALLOW_PRIVATE") == "1":
        return True
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    except Exception:  # noqa: BLE001
        return False
    return bool(addrs) and all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addrs)


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        from urllib.parse import urlparse
        u = urlparse(newurl)
        if u.scheme not in ("http", "https") or not _public_host(u.hostname or ""):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SafeRedirect)


def fetch_image(url, timeout, max_bytes=8 << 20):
    """one image URL -> bytes, or b"" (dead / slow / not an image / not a public host). Polite: one GET, no retries (img2dataset-like)."""
    try:
        from urllib.parse import urlparse
        u = urlparse(url)
        if u.scheme not in ("http", "https") or not _public_host(u.hostname or ""):
            return b""
        req = urllib.request.Request(url, headers={"User-Agent": os.environ.get("PREP_UA", "byte-model-research/1.0 (img2dataset-compatible)")})
        with _OPENER.open(req, timeout=timeout) as r:
            b = r.read(max_bytes + 1)
        return b if 0 < len(b) <= max_bytes and (b[:3] == b"\xff\xd8\xff" or b[:4] in (b"\x89PNG", b"RIFF", b"GIF8")) else b""
    except Exception:  # noqa: BLE001
        return b""


def url_samples(path, spec, long_mode):
    """'urls' format (DataComp / Recap-DataComp / COYO / PD12M / LAION metadata parquet): caption first (rows that fail the caption
    rules are never fetched), then the surviving URLs are fetched by a thread pool (spec "threads", default 32; "timeout" 10 s), in
    row order. Yields (key, image bytes or b"", caption); b"" = dead."""
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor
    pf = pq.ParquetFile(path); names = set(pf.schema_arrow.names); ucol = spec.get("url_col", "url")
    ccols = [c for c in spec.get("caption", []) if c in names]
    if ucol not in names or not ccols:
        raise ValueError(f"{spec['name']}: need url column {ucol!r} and a caption column of {spec.get('caption')} in {sorted(names)[:12]}")
    lim = int(spec.get("rows_per_shard", 0)) or None; n = 0
    with ThreadPoolExecutor(int(spec.get("threads", 32))) as ex:
        for b in pf.iter_batches(columns=[ucol] + ccols, batch_size=1024):
            d = b.to_pydict(); rows = []
            for q in range(b.num_rows):
                if lim is not None and n >= lim:
                    break
                n += 1
                txt = next((str(d[c][q]) for c in ccols if d[c][q] is not None and str(d[c][q]).strip()), None)
                rows.append((f"{n - 1}", d[ucol][q], txt, caption_verdict(txt, long_mode)[1] is None and bool(d[ucol][q])))
            got = ex.map(lambda r: fetch_image(r[1], float(spec.get("timeout", 10))) if r[3] else b"", rows)
            for (k, u, txt, want), img in zip(rows, got):
                yield k, img, txt
            if lim is not None and n >= lim:
                return


def shard(job):
    src, i, url, off, cap, tmp = job
    spec = _G["specs"].get(src, {"name": src, "format": "wds", "caption": ["txt"]})
    long_mode = spec.get("long_captions", _G["long_mode"])
    done = Path(tmp) / f"done-{src}-{i:04d}.json"
    if done.exists():
        r = json.loads(done.read_text())
        if r.get("off") == off and r.get("cap") == cap:
            return r
        done.unlink()                                  # stale (another layout): redo
    t0 = time.time(); st = {"cap_long_or_bad": 0, "no_caption": 0, "hidden_pair": 0, "val_caption": 0, "val_image_dup": 0, "decode": 0, "overflow": 0}
    rc = 0
    for attempt in range(3):
        mm = np.lib.format.open_memmap(_G["store"], mode="r+")
        caps, noflip, k, err = [], [], 0, None
        for key in list(st):
            st[key] = 0
        h = hashlib.sha256(); p = None; dl = Path(tmp) / f"dl-{src}-{i:04d}.parquet"
        try:
            if spec["format"] == "urls":
                if url.startswith(("http://", "https://")):
                    subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30", "-o", str(dl), url],
                                   check=True, timeout=7200); it = url_samples(str(dl), spec, long_mode)
                else:
                    it = url_samples(url.replace("file://", ""), spec, long_mode)
            elif spec["format"] == "parquet":
                if url.startswith(("http://", "https://")):
                    subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30", "-o", str(dl), url],
                                   check=True, timeout=7200); it = parquet_samples(str(dl), spec)
                else:
                    it = parquet_samples(url.replace("file://", ""), spec)
            else:
                # review note: a stalled CDN connection must not hang the worker (curl aborts under 100 kB/s for 120 s)
                p = subprocess.Popen(["curl", "-sfL", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30", "--speed-limit", "100000",
                                      "--speed-time", "120", url], stdout=subprocess.PIPE)
                it = samples(p.stdout, spec)
            for key, img, txt in it:
                c, why, tr = caption_verdict(txt, long_mode)
                st["truncated"] = st.get("truncated", 0) + tr
                if why:
                    st[why] += 1; continue
                if not img:                       # "urls" format: dead link / timeout / not an image (fetched only if the caption passed)
                    st["dead_url"] = st.get("dead_url", 0) + 1; continue
                lc = c.lower()
                try:
                    a = C.load_img(io.BytesIO(img), C.S)
                except Exception:
                    st["decode"] += 1; continue
                if is_val_dup(a, dhash(a)):
                    st["val_image_dup"] += 1; continue
                if k >= cap:
                    st["overflow"] += 1; continue
                mm[off + k] = a; h.update(a.tobytes()); caps.append(c); noflip.append(bool(C.LR_RE.search(lc))); k += 1
        except Exception as e:  # noqa: BLE001  (truncated stream / bad tar / bad parquet): retry the whole shard (slot writes are idempotent)
            err = f"{type(e).__name__}: {str(e)[:120]}"
        if p is not None:
            if err is not None and p.poll() is None:   # mid-shard exception: curl may block on a full pipe; kill it before waiting
                p.kill()
            if err is None:   # review note: success: let curl finish writing (tar padding) before closing its pipe
                try:
                    p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    p.kill()
            try:
                p.stdout.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                rc = p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill(); rc = p.wait()
        else:
            rc = 0
        mm.flush(); del mm; dl.unlink(missing_ok=True)
        if err is None and rc == 0:
            r = {"src": src, "shard": i, "off": off, "cap": cap, "kept": k, "caps": caps, "noflip": noflip, "stats": st,
                 "block_sha256": h.hexdigest(), "seconds": round(time.time() - t0, 1), "attempts": attempt + 1}
            tmpf = done.with_suffix(".tmp"); tmpf.write_text(json.dumps(r)); os.replace(tmpf, done)
            return r
        time.sleep(5 * (attempt + 1))
    return {"src": src, "shard": i, "off": off, "cap": cap, "failed": f"curl rc {rc}, {err}"}


def load_sources(arg, a):
    """--sources: comma-separated preset names, a JSON list (or one object), or a path to a .json file. None -> legacy cc3m/cc12m flags."""
    if not arg:
        out = []
        for name, n in (("cc3m", a.cc3m_shards), ("cc12m", a.cc12m_shards)):
            if n > 0:
                out.append(dict(PRESETS[name], name=name, url=SRC[name][0], info=SRC[name][1], shards=n))
        return out
    if arg.strip().startswith(("[", "{")):
        raw = json.loads(arg)
    elif arg.endswith(".json") and Path(arg).exists():
        raw = json.loads(Path(arg).read_text())
    else:
        raw = [x.strip() for x in arg.split(",") if x.strip()]
    raw = raw if isinstance(raw, list) else [raw]
    out = []
    for x in raw:
        if isinstance(x, str):
            if x not in PRESETS:
                raise SystemExit(f"PREP_FAIL unknown source preset {x!r} (presets: {', '.join(PRESETS)})")
            x = dict(PRESETS[x], name=x)
            if x["name"] in SRC:
                x.update(url=SRC[x["name"]][0], info=SRC[x["name"]][1])
        x = dict(x); x.setdefault("format", "wds"); x.setdefault("caption", ["txt"])
        if not NAME_RE.match(x.get("name", "")) or x["format"] not in ("wds", "parquet", "urls"):
            raise SystemExit(f"PREP_FAIL bad source spec {json.dumps(x)[:200]} (name [a-z0-9_]+, format wds|parquet|urls)")
        if "map" in x["caption"] and "caption_map" not in x:
            raise SystemExit(f"PREP_FAIL source {x['name']}: caption 'map' needs caption_map")
        out.append(x)
    if len({x["name"] for x in out}) != len(out):
        raise SystemExit("PREP_FAIL duplicate source names")
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tmp", required=True)
    ap.add_argument("--cc3m-shards", type=int, default=576); ap.add_argument("--cc12m-shards", type=int, default=2176)
    ap.add_argument("--workers", type=int, default=0); ap.add_argument("--val-rows", type=int, default=1024)
    ap.add_argument("--dup-bits", type=int, default=6); ap.add_argument("--dup-mae", type=float, default=10.0)
    ap.add_argument("--long-captions", choices=["drop", "truncate"], default="drop",
                    help="captions > 128 B: drop the row (M's rule, default; ~29%% of CC12M) or cut at a word boundary")
    ap.add_argument("--max-per-shard", type=int, default=0); ap.add_argument("--max-failed-frac", type=float, default=0.02)
    ap.add_argument("--sources", default="", help="preset names (comma list), a JSON list of specs, or a .json file; empty = "
                    "--cc3m-shards / --cc12m-shards (the 1B default). See the module docstring")
    a = ap.parse_args(); out = Path(a.out); tmp = Path(a.tmp); out.mkdir(parents=True, exist_ok=True); tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); w = a.workers or max(4, (os.cpu_count() or 8) - 2)
    co = C.CocoData(Path(a.coco)); Nc = len(co.train72)
    # leakage references: every COCO val2017 caption (normalised) + dHash / 16x16 thumbnail of every val2017 image
    vcap = tmp / "val-captions.json"; vnpz = tmp / "val-hash.npz"
    if not vnpz.exists():
        vcap.write_text(json.dumps(sorted({norm_cap(c) for cs in co.cap_val for c in cs})))
        v = np.asarray(co.val72)
        np.savez(tmp / "val-hash.tmp.npz", dhash=np.array([dhash(x) for x in v], dtype=np.uint64), thumb16=np.stack([thumb16(x) for x in v]).astype(np.uint8))
        os.replace(tmp / "val-hash.tmp.npz", vnpz)
    specs = load_sources(a.sources, a)
    if not specs:
        raise SystemExit("PREP_FAIL no web sources")
    # the shard layout (URLs + slot sizes) is resolved ONCE and saved: a resumed run reuses it even if a repo listing changed since
    lay = tmp / "layout.json"
    want = [{k: v for k, v in x.items() if not k.startswith("_")} for x in specs] + [{"long_captions": a.long_captions, "coco_rows": Nc}]
    if lay.exists() and json.loads(lay.read_text()).get("specs") == want:
        L = json.loads(lay.read_text())["shards"]
    else:
        L = {x["name"]: [list(t) for t in zip(*(lambda u: (u, slot_caps(x, u, a.max_per_shard)))(shard_urls(x)))] for x in specs}
        lay.with_suffix(".tmp").write_text(json.dumps({"specs": want, "shards": L})); os.replace(lay.with_suffix(".tmp"), lay)
    for x in specs:
        if "map" in x["caption"]:
            x["_map_db"] = build_caption_map(x, tmp)
    jobs, off = [], Nc
    for x in specs:
        for i, (url, cap) in enumerate(L[x["name"]]):
            jobs.append((x["name"], i, url, off, cap, str(tmp))); off += cap
    UB = off; store = out / "train72.npy"
    if store.exists():
        mm = np.load(store, mmap_mode="r")
        if mm.shape != (UB, C.S, C.S, 3):
            raise SystemExit(f"PREP_FAIL existing {store} has shape {mm.shape}, layout needs {(UB, C.S, C.S, 3)} (different shard args?)")
        del mm
    else:
        np.lib.format.open_memmap(store, mode="w+", dtype=np.uint8, shape=(UB, C.S, C.S, 3)).flush()   # sparse: no disk until written
    if not (tmp / "coco-copied.ok").exists():
        mm = np.lib.format.open_memmap(store, mode="r+")
        for b in range(0, Nc, 20000):
            e = min(Nc, b + 20000); mm[b:e] = co.train72[b:e]
        mm.flush(); del mm; (tmp / "coco-copied.ok").write_text(str(Nc))
    print(f"PREP layout: {Nc} COCO rows + {len(jobs)} shards, {UB} slot rows ({UB * C.S * C.S * 3 / 1e9:.0f} GB sparse), workers {w}", flush=True)
    res = {}
    for j in jobs:                                   # resume: shards finished by an earlier (preempted) attempt
        dj = tmp / f"done-{j[0]}-{j[1]:04d}.json"
        if dj.exists():
            r = json.loads(dj.read_text())
            if r.get("off") == j[3] and r.get("cap") == j[4]:
                res[(j[0], j[1])] = r
    if res:
        print(f"PREP resume: {len(res)}/{len(jobs)} shards already done", flush=True)
    for p in range(3):
        todo = [j for j in jobs if (j[0], j[1]) not in res]
        if not todo:
            break
        if p:   # 2026-11-24 review: a pass-level back-off (HF rate limiting / CDN blips clear in minutes, not seconds)
            wait = int(os.environ.get("PREP_PASS_WAIT_S", "180")) * p
            print(f"PREP pass {p + 1}: {len(todo)} shards left, waiting {wait}s first", flush=True); time.sleep(wait)
        stall = float(os.environ.get("PREP_STALL_S", "1800"))   # review note: no shard finished for this long -> end the pass (next pass retries)
        with Pool(w, initializer=_init, initargs=(str(store), str(vnpz), a.dup_bits, a.dup_mae, str(vcap), a.long_captions,
                                               {x["name"]: x for x in specs})) as pool:
            it = pool.imap_unordered(shard, todo)
            for k in range(len(todo)):
                try:
                    r = it.next(timeout=stall)
                except StopIteration:
                    break
                except __import__("multiprocessing").TimeoutError:
                    print(f"PREP pass {p + 1}: no shard finished in {stall:.0f}s (stalled or dead worker): ending the pass", flush=True)
                    pool.terminate(); break
                if "failed" not in r:
                    res[(r["src"], r["shard"])] = r
                if k % 50 == 0:
                    print(f"PREP pass {p + 1} shard {k + 1}/{len(todo)} ok {len(res)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    failed = [(j[0], j[1]) for j in jobs if (j[0], j[1]) not in res]
    if len(failed) > a.max_failed_frac * len(jobs):
        raise SystemExit(f"PREP_FAIL {len(failed)}/{len(jobs)} shards failed 3 passes (first: {failed[:5]})")
    # assemble captions / splits / manifest (holes: empty caption list, in no split)
    caps = list(co.cap_train) + [[] for _ in range(UB - Nc)]
    ids = list(co.train_ids) + [""] * (UB - Nc)
    noflip = np.zeros(UB, bool); sp0 = dict(np.load(Path(a.coco) / "splits.npz")); noflip[:Nc] = sp0["noflip"][:Nc]
    kept = {x["name"]: [] for x in specs}; stats = {}; blocks = []
    for j in jobs:
        r = res.get((j[0], j[1]))
        if r is None:
            continue
        o = r["off"]
        for q, c in enumerate(r["caps"]):
            caps[o + q] = [c]; ids[o + q] = f"{r['src']}-{r['shard']:04d}-{q}"
        noflip[o:o + r["kept"]] = r["noflip"]
        kept[r["src"]].append(np.arange(o, o + r["kept"]))
        for s, v in r["stats"].items():
            stats.setdefault(r["src"], {}).setdefault(s, 0); stats[r["src"]][s] += v
        blocks.append({"src": r["src"], "shard": r["shard"], "off": o, "kept": r["kept"], "sha256": r["block_sha256"]})
    kc = {s: (np.concatenate(v) if v else np.zeros(0, np.int64)) for s, v in kept.items()}
    vr = {s: min(a.val_rows, len(kc[s]) // 10) for s in kc}
    sp = dict(sp0)
    for s_ in kc:
        sp[f"{s_}_val"] = kc[s_][len(kc[s_]) - vr[s_]:] if vr[s_] else np.zeros(0, np.int64)
    alias = None
    if "cc3m" not in kc:   # the trainer's web-val monitor reads "cc3m_val": the first source's held-out rows stand in
        alias = specs[0]["name"]; sp["cc3m_val"] = sp[f"{alias}_val"]
    sp["train"] = np.concatenate([sp0["train"]] + [kc[s_][:len(kc[s_]) - vr[s_]] for s_ in kc]).astype(np.int64)
    sp["noflip"] = noflip
    np.savez(out / "splits.npz", **sp)
    import shutil
    shutil.copy(Path(a.coco) / "val72.npy", out / "val72.npy")
    cj = json.loads((Path(a.coco) / "captions.json").read_text()); cj["train"] = caps; cj["train_ids"] = ids
    (out / "captions.json").write_text(json.dumps(cj))
    (out / "store-blocks.json").write_text(json.dumps(blocks))
    man = json.loads((Path(a.coco) / "manifest.json").read_text())
    man["mix"] = {"coco_train_rows": Nc, "slot_rows": UB, **{f"{s_}_rows": int(len(kc[s_])) for s_ in kc}, "web_val_alias": alias,
                  "train_rows": int(len(sp["train"])), "coco_frac_natural": round(len(sp0["train"]) / max(1, len(sp["train"])), 4),
                  "dropped": stats, "long_captions": a.long_captions, "failed_shards": failed, "shards": len(jobs), "val_rows": vr,
                  "dedupe": {"val_captions": "normalised exact match vs all COCO val2017 captions",
                             "val_images": f"dHash hamming <= {a.dup_bits} and 16x16 MAE <= {a.dup_mae} vs all 5000 COCO val2017 images"},
                  "sources": {x["name"]: {k: v for k, v in x.items() if not k.startswith("_")} for x in specs}, "seconds": round(time.time() - t0)}
    man["counts"]["train"] = int(len(sp["train"]))
    man["sha256"] = {f: sha(out / f) for f in ("val72.npy", "captions.json", "splits.npz", "store-blocks.json")}
    man["sha256_note"] = "train72.npy (~200 GB, sparse) is not hashed as a whole: store-blocks.json has the sha256 of every shard's written rows"
    (out / "manifest.json.tmp").write_text(json.dumps(man, indent=1)); os.replace(out / "manifest.json.tmp", out / "manifest.json")
    print("PREP_DONE " + json.dumps({k: v for k, v in man["mix"].items() if k not in ("sources", "dedupe")}), flush=True)


if __name__ == "__main__":
    main()
