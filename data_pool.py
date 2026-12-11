import io
import json
import os
import re
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from utils import jdump, jload

IMG_EXT = {"jpg", "jpeg", "png", "webp"}
TXT_EXT = {"txt", "caption", "cap"}


def to_store(im, store_res):
    im = im.convert("RGB")
    w, h = im.size
    s = store_res / min(w, h)
    im = im.resize((max(store_res, round(w * s)), max(store_res, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - store_res) // 2, (h - store_res) // 2
    return np.asarray(im.crop((left, top, left + store_res, top + store_res)), dtype=np.uint8)


def decode_bytes(data, store_res):
    try:
        im = Image.open(io.BytesIO(data))
        im.draft("RGB", (store_res * 2, store_res * 2))
        return to_store(im, store_res)
    except Exception:
        return None


def iter_tar_samples(path):
    cur_key, cur = None, {}
    with tarfile.open(path, "r|*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            stem, _, ext = member.name.rpartition(".")
            ext = ext.lower()
            if cur_key is not None and stem != cur_key:
                yield cur
                cur = {}
            cur_key = stem
            f = tf.extractfile(member)
            if f is None:
                continue
            if ext in IMG_EXT:
                cur["img"] = f.read()
            elif ext in TXT_EXT:
                cur["txt"] = f.read().decode("utf-8", "ignore")
            elif ext == "json":
                cur["json"] = f.read()
    if cur:
        yield cur


def list_train_shards(cfg):
    api, per_source = HfApi(), []
    for si, source in enumerate(cfg.sources):
        try:
            files = api.list_repo_files(source, repo_type="dataset")
        except Exception as e:
            print(f"  bỏ qua nguồn {source}: {type(e).__name__}")
            continue
        shards = sorted(f for f in files if f.endswith(".tar") and "train" in f.lower())
        if not shards:
            print(f"  {source}: không thấy shard train, bỏ qua")
            continue
        order = np.random.RandomState(cfg.seed + si).permutation(len(shards))
        per_source.append([(source, shards[i]) for i in order])
    if not per_source:
        raise RuntimeError("Không nguồn nào có shard train. Kiểm tra lại tên dataset trong config.SOURCES")
    out = []
    for k in range(max(len(p) for p in per_source)):
        for p in per_source:
            if k < len(p):
                out.append(p[k])
    return out


def clean_caption(caption):
    return re.sub(r"<person>", "person", caption, flags=re.I).strip()


def process_shard(cfg, source, fname):
    stem = Path(fname).stem
    npy, js = cfg.parts_dir / f"{stem}.npy", cfg.parts_dir / f"{stem}.json"
    if npy.exists() and js.exists():
        return len(jload(js))
    local = None
    for _ in range(3):
        try:
            local = hf_hub_download(source, fname, repo_type="dataset", local_dir=str(cfg.hf_tmp))
            break
        except Exception as e:
            print("  lỗi tải, thử lại:", type(e).__name__)
            time.sleep(5)
    if local is None:
        raise RuntimeError(f"Không tải được {fname}")
    raws, caps = [], []
    for sample in iter_tar_samples(local):
        caption = sample.get("txt")
        if caption is None and "json" in sample:
            try:
                caption = json.loads(sample["json"]).get("caption")
            except Exception:
                caption = None
        if "img" in sample and caption and len(caption.strip()) >= 3:
            raws.append(sample["img"])
            caps.append(clean_caption(caption))
    with ThreadPoolExecutor(4) as ex:
        arrays = list(ex.map(lambda b: decode_bytes(b, cfg.store_res), raws))
    keep = [i for i, a in enumerate(arrays) if a is not None]
    stacked = np.stack([arrays[i] for i in keep])
    caps = [caps[i] for i in keep]
    tmp = cfg.parts_dir / f"{stem}.tmp.npy"
    np.save(tmp, stacked)
    os.replace(tmp, npy)
    jdump(caps, js)
    try:
        os.remove(local)
    except OSError:
        pass
    return len(caps)


def download_pool(cfg):
    shards = list_train_shards(cfg)
    print(f"{len(shards)} shard train từ {cfg.sources}")
    total, t0 = 0, time.time()
    for i, (source, fname) in enumerate(shards):
        if total >= cfg.n_pool:
            break
        n = process_shard(cfg, source, fname)
        total += n
        print(f"  shard {i:3d} ({Path(fname).name}): +{n:5d} cặp | tổng {total:,}/{cfg.n_pool:,} | {(time.time() - t0) / 60:.1f} phút")
    if total < min(cfg.n_pool, 5000):
        raise RuntimeError("Quá ít dữ liệu, kiểm tra lại config.SOURCES")
    return shards


def load_pool(cfg, shards, n_target=None):
    n_target = n_target or cfg.n_pool
    stems = [
        Path(f).stem
        for _, f in shards
        if (cfg.parts_dir / f"{Path(f).stem}.json").exists() and (cfg.parts_dir / f"{Path(f).stem}.npy").exists()
    ]
    caps_all, sizes, used = [], [], []
    for s in stems:
        c = jload(cfg.parts_dir / f"{s}.json")
        caps_all.append(c)
        sizes.append(len(c))
        used.append(s)
        if sum(sizes) >= n_target:
            break
    n = min(n_target, sum(sizes))
    imgs = np.empty((n, cfg.store_res, cfg.store_res, 3), np.uint8)
    caps, pos = [], 0
    for s, c in zip(used, caps_all):
        if pos >= n:
            break
        arr = np.load(cfg.parts_dir / f"{s}.npy", mmap_mode="r")
        k = min(len(c), n - pos)
        imgs[pos:pos + k] = arr[:k]
        caps.extend(c[:k])
        pos += k
    return imgs, caps
