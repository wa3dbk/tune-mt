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


def _toy_systems():
    ref = ["the cat sat on the mat", "a dog barks loudly", "we went home late", "it is raining today",
           "she reads a long book", "they play football"]
    good = list(ref[:3]) + ["it rains today", "she is reading a long book", "they play soccer"]
    mid = ["the cat sat on a mat", "a dog barks", "we go home late"] + list(ref[3:])
    bad = ["cat mat", "dog", "home", "rain", "book", "ball"]
    noisy = ["the cat is on the mat", "the dog barked loudly", "we went home", "it was raining",
             "she read a book", "they played football"]
    return [good, mid, bad, noisy], [ref], ["good", "mid", "bad", "noisy"]


def test_forward_selection_curve():
    systems, refs, names = _toy_systems()
    res = mbr.forward_selection(systems, refs, utility="chrf++", metric="chrf++", max_size=6, names=names,
                                test=systems, test_refs=refs)
    steps = res["steps"]
    assert [s["size"] for s in steps] == list(range(1, 7))
    best_single = max(res["single"], key=res["single"].get)
    assert steps[0]["members"] == {best_single: 1}
    assert steps[0]["dev"] == res["single"][best_single]
    assert res["selected"] == 1 + max(range(len(steps)), key=lambda i: (steps[i]["dev"], -i))
    assert "bad" not in res["members"]
    # the selected ensemble applied to "test" equals weighted MBR over its members
    if len(res["members"]) >= 3:
        mem = list(res["members"])
        out, _ = mbr.select([systems[names.index(m)] for m in mem], utility="chrf++",
                            weights=[res["members"][m] for m in mem])
        assert out == res["test_output"]
    # no replacement: each system at most once, curve stops at the number of systems
    nr = mbr.forward_selection(systems, refs, utility="chrf++", max_size=10, replacement=False, names=names)
    assert len(nr["steps"]) == 4 and all(c == 1 for c in nr["steps"][-1]["members"].values())
    with pytest.raises(ConfigError):
        mbr.forward_selection(systems, refs, names=names, size=50)


def test_mbr_select_cli(tmp_path):
    from tune_mt.cli import main
    systems, refs, names = _toy_systems()
    for n, s in zip(names, systems):
        (tmp_path / f"{n}.txt").write_text("\n".join(s) + "\n")
    (tmp_path / "ref.txt").write_text("\n".join(refs[0]) + "\n")
    args = ["mbr-select", "--ref", str(tmp_path / "ref.txt"), "--test-ref", str(tmp_path / "ref.txt"),
            "--utility", "chrf++", "--max-size", "5", "--out", str(tmp_path / "out.txt"),
            "--report", str(tmp_path / "rep.json"), "--curve", str(tmp_path / "curve.tsv")]
    for n in names:
        args += ["--hyp", f"{n}={tmp_path / (n + '.txt')}", "--test-hyp", f"{n}={tmp_path / (n + '.txt')}"]
    assert main(args) == 0
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert len(rep["steps"]) == 5 and "test" in rep["steps"][0]
    assert len((tmp_path / "out.txt").read_text().splitlines()) == 6
    assert (tmp_path / "curve.tsv").read_text().splitlines()[0].startswith("step\tsize\tadded\tdev\ttest")
