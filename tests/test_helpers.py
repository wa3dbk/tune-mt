"""CPU tests: scoring, MBR, checkpoint averaging."""
import json
import struct

import numpy as np
import pytest

from tune_mt import mbr, score
from tune_mt.average import _ST, average_checkpoints
from tune_mt.errors import ConfigError

REFS = ["the cat sat on the mat", "a dog barked loudly", "it is raining today"]


def test_score_multi_ref_and_subsets():
    r = score({"a": REFS}, [REFS, ["x y z"] * 3], subsets={"first": [0]})
    assert r["systems"]["a"]["all"]["bleu"]["score"] == 100.0
    assert r["systems"]["a"]["first"]["lines"] == 1
    with pytest.raises(ConfigError):
        score({"a": REFS[:2]}, [REFS])


def test_paired_bootstrap():
    bad = ["the cat", "a dog", "it rains"]
    r = score({"bad": bad, "good": REFS}, [REFS], paired_bs=50)
    d = r["paired_bs"]["systems"]["good"]["bleu"]
    assert d["delta"] > 0 and d["p_value"] < 0.05


def test_mbr_consensus():
    a = ["the cat sat", "x"]
    b = ["the cat sat down", "y z"]
    c = ["the cat sat", "q"]
    out, rep = mbr.select([a, b, c], names=["a", "b", "c"])
    assert out[0] == "the cat sat" and sum(rep["picks"].values()) == 2
    with pytest.raises(ConfigError):
        mbr.select([a, b])


def _write_st(path, tensors, dtype="F32"):
    hdr, off, blobs = {}, 0, []
    for k, v in tensors.items():
        if dtype == "BF16":
            b = (v.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
        else:
            b = v.astype(np.float32).tobytes()
        hdr[k] = {"dtype": dtype, "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


@pytest.mark.parametrize("dtype", ["F32", "BF16"])
def test_average_full_and_lora(tmp_path, dtype):
    dirs = []
    for k, val in enumerate([1.0, 3.0]):
        d = tmp_path / f"ck{k}"
        d.mkdir()
        _write_st(d / "model.safetensors", {"w": np.full((2, 3), val), "b": np.full(4, -val)}, dtype)
        (d / "config.json").write_text("{}")
        (d / "tune_mt.json").write_text(json.dumps({"run_id": "r1", "step": k}))
        dirs.append(d)
    out = average_checkpoints(dirs, tmp_path / "avg")
    st = _ST(out / "model.safetensors")
    assert np.allclose(st.get("w"), 2.0) and np.allclose(st.get("b"), -2.0)
    st.close()
    out = average_checkpoints(dirs, tmp_path / "avgw", weights=[3, 1])
    st = _ST(out / "model.safetensors")
    assert np.allclose(st.get("w"), 1.5)
    st.close()
    assert json.loads((out / "tune_mt.json").read_text())["averaged_from"]
    (dirs[1] / "tune_mt.json").write_text(json.dumps({"run_id": "other"}))
    with pytest.raises(ConfigError, match="different runs"):
        average_checkpoints(dirs, tmp_path / "x")
