"""Checkpoint averaging for LoRA adapters and full models (safetensors), without torch or a GPU.

LoRA: lora_A and lora_B are averaged independently (standard checkpoint averaging; checkpoints of one run share
a trajectory, so A/B stay aligned). Full models: every tensor is averaged in float32 and written back in its
original dtype (float32, float16 or bfloat16).
"""

from __future__ import annotations

import json
import mmap
import shutil
import struct
from pathlib import Path

import numpy as np

from .errors import ConfigError

_NP = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "BF16": np.uint16,
       "I64": np.int64, "I32": np.int32, "I8": np.int8, "U8": np.uint8, "BOOL": np.bool_}


def _read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return n, hdr


class _ST:
    """Memory-mapped safetensors reader."""

    def __init__(self, path):
        self.path = path
        self.n, self.hdr = _read_header(path)
        self.meta = self.hdr.pop("__metadata__", None)
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def get(self, k) -> np.ndarray:
        v = self.hdr[k]
        a, b = v["data_offsets"]
        off = 8 + self.n
        arr = np.frombuffer(self.mm, dtype=_NP[v["dtype"]], count=(b - a) // np.dtype(_NP[v["dtype"]]).itemsize,
                            offset=off + a).reshape(v["shape"])
        if v["dtype"] == "BF16":
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        return arr

    def close(self):
        self.mm.close()
        self.f.close()


def _to_dtype(arr32: np.ndarray, dtype: str) -> bytes:
    if dtype == "BF16":
        u = arr32.astype(np.float32).view(np.uint32)
        u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16  # round to nearest even
        return u.astype(np.uint16).tobytes()
    return arr32.astype(_NP[dtype]).tobytes()


def _write_streaming(path, specs: dict, meta, produce):
    """specs: name -> (dtype_str, shape); produce(name) -> bytes. Writes tensors one at a time."""
    hdr, off = {}, 0
    for k in sorted(specs):
        dt, shape = specs[k]
        nbytes = int(np.prod(shape, dtype=np.int64)) * (2 if dt == "BF16" else np.dtype(_NP[dt]).itemsize)
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
    if meta:
        hdr["__metadata__"] = meta
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for k in sorted(specs):
            b = produce(k)
            assert len(b) == hdr[k]["data_offsets"][1] - hdr[k]["data_offsets"][0], k
            f.write(b)


def _weight_files(d: Path):
    if (d / "adapter_model.safetensors").is_file():
        return ["adapter_model.safetensors"]
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        return sorted(set(json.loads(idx.read_text())["weight_map"].values()))
    if (d / "model.safetensors").is_file():
        return ["model.safetensors"]
    if any(d.glob("*.bin")):
        raise ConfigError(f"{d}: only safetensors checkpoints can be averaged (found .bin)")
    raise ConfigError(f"{d}: no adapter_model.safetensors / model.safetensors")


def average_checkpoints(ckpts, out, weights=None, allow_different_runs=False) -> Path:
    """Average checkpoints `ckpts` (dirs) into `out`. Returns the output path."""
    ckpts = [Path(c) for c in ckpts]
    out = Path(out)
    if len(ckpts) < 2:
        raise ConfigError("averaging needs at least two checkpoints")
    for c in ckpts:
        if not c.is_dir():
            raise ConfigError(f"not a directory: {c}")
    w = np.array(weights if weights else [1.0] * len(ckpts), dtype=np.float64)
    if len(w) != len(ckpts) or w.sum() <= 0:
        raise ConfigError("--weights must have one positive value per checkpoint")
    w = w / w.sum()
    files = _weight_files(ckpts[0])
    for c in ckpts[1:]:
        if _weight_files(c) != files:
            raise ConfigError(f"{c} has different weight files than {ckpts[0]}")
    tms = [json.loads((c / "tune_mt.json").read_text()) if (c / "tune_mt.json").is_file() else None for c in ckpts]
    runs = {t.get("run_id") for t in tms if t}
    if len(runs) > 1 and not allow_different_runs:
        raise ConfigError(f"checkpoints come from different runs {sorted(runs)}; pass --allow-different-runs "
                          f"to average them anyway")
    if files == ["adapter_model.safetensors"]:
        acfgs = [json.loads((c / "adapter_config.json").read_text()) for c in ckpts]
        sig = lambda a: (str(a.get("base_model_name_or_path")).rstrip("/"), a.get("r"),
                         sorted(a["target_modules"]) if isinstance(a.get("target_modules"), list)
                         else a.get("target_modules"))
        for a in acfgs[1:]:
            if sig(a) != sig(acfgs[0]):
                raise ConfigError("adapters differ in base model, r or target modules")
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for fname in files:
        readers = [_ST(c / fname) for c in ckpts]
        try:
            keys = list(readers[0].hdr)
            for r in readers[1:]:
                if set(r.hdr) != set(keys):
                    raise ConfigError(f"{fname}: tensor names differ between checkpoints")
            def produce(k):
                v = readers[0].hdr[k]
                if v["dtype"] not in ("F32", "F16", "BF16", "F64"):
                    return readers[0].get(k).tobytes()
                acc = np.zeros(v["shape"], dtype=np.float32)
                for wi, r in zip(w, readers):
                    acc += np.float32(wi) * r.get(k).astype(np.float32)
                return _to_dtype(acc, v["dtype"])
            specs = {k: (readers[0].hdr[k]["dtype"], readers[0].hdr[k]["shape"]) for k in keys}
            _write_streaming(tmp / fname, specs, readers[0].meta, produce)
        finally:
            for r in readers:
                r.close()
    skip = set(files) | {"optimizer.pt", "scheduler.pt", "rng_state.pt", "trainer_state.json", "tune_mt.json",
                         "train_log.jsonl", "train_config.yaml"}
    for f in ckpts[0].iterdir():
        if f.is_file() and f.name not in skip:
            shutil.copy2(f, tmp / f.name)
    tm = dict(tms[0] or {})
    tm["averaged_from"] = [str(c) for c in ckpts]
    tm["average_weights"] = [round(float(x), 6) for x in w]
    tm.pop("step", None)
    (tmp / "tune_mt.json").write_text(json.dumps(tm, indent=2, ensure_ascii=False))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return out
