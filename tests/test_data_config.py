"""CPU tests: TSV loading, up-sampling, configs, recipes, CLI validation."""
import json
from pathlib import Path

import pytest

from tune_mt import data, profiles
from tune_mt.cli import main
from tune_mt.config import TrainConfig, list_recipes, load_yaml
from tune_mt.errors import ConfigError


def _tsv(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    return str(p)


def test_quotes_are_plain_characters(tmp_path):
    f = _tsv(tmp_path, "q.tsv", [['he said "hi', 'x', 'g', '1'], ['b"', 'y', 'g', '1']])
    ds = data.load([f], {"src": 0, "tgt": 1, "group": 2})
    assert ds.src == ['he said "hi', 'b"']


def test_upsample_groups_flags(tmp_path):
    f = _tsv(tmp_path, "a.tsv", [["s1", "t1", "c1", "1"], ["s2", "t2", "c1", "0"], ["s3", "t3", "c2", "1"]])
    ds = data.load([data.DataSource.parse(f + "*2")], {"src": 0, "tgt": 1, "group": 2, "train_flag": 3})
    assert len(ds) == 6 and ds.train_rows == [0, 2, 3, 5]
    assert ds.run_start == [0, 0, 2, 3, 3, 5]  # copies are separate groups


def test_header_and_names(tmp_path):
    f = _tsv(tmp_path, "h.tsv", [["Text", "Translation"], ["a", "b"]])
    ds = data.load([f], {"src": "Text", "tgt": "Translation"}, header=True)
    assert ds.src == ["a"] and ds.tgt == ["b"]
    with pytest.raises(ConfigError, match="not in header"):
        data.load([f], {"src": "Nope", "tgt": "Translation"}, header=True)


def test_short_row_reports_line(tmp_path):
    f = _tsv(tmp_path, "s.tsv", [["a", "b", "g"], ["c", "d"]])
    with pytest.raises(ConfigError, match=r"s.tsv:2"):
        data.load([f], {"src": 0, "tgt": 1, "group": 2})


def test_no_training_rows(tmp_path):
    f = _tsv(tmp_path, "z.tsv", [["a", "b", "0"]])
    with pytest.raises(ConfigError, match="selects no rows"):
        data.load([f], {"src": 0, "tgt": 1, "train_flag": 2})


def test_blank_lines_kept(tmp_path):
    p = tmp_path / "in.txt"
    p.write_text("a\n\nb\n")
    assert data.read_lines(str(p)) == ["a", "", "b"]


def _nllb_dir(tmp_path):
    d = tmp_path / "nllb"
    d.mkdir()
    (d / "config.json").write_text('{"model_type": "m2m_100", "d_model": 1024, "encoder_layers": 2}')
    return str(d)


def _llm_dir(tmp_path, mtype="gemma3"):
    d = tmp_path / mtype
    d.mkdir()
    (d / "config.json").write_text('{"model_type": "%s"}' % mtype)
    return str(d)


def test_profiles(tmp_path):
    assert profiles.inspect(_nllb_dir(tmp_path)).profile.name == "nllb"
    assert profiles.inspect(_llm_dir(tmp_path, "gemma3")).profile.train_autocast_bf16
    assert profiles.inspect(_llm_dir(tmp_path, "qwen3")).profile.chat_template_kwargs == {"enable_thinking": False}
    assert profiles.inspect(_llm_dir(tmp_path, "llama")).profile.name == "generic-causal"


def test_finalize_defaults(tmp_path):
    f = _tsv(tmp_path, "t.tsv", [["a", "b"]])
    nl = profiles.inspect(_nllb_dir(tmp_path))
    c = TrainConfig(model="m", train=[f], output_dir="o").finalize(nl)
    assert (c.finetune, c.optimizer, c.lr, c.quant) == ("full", "adafactor", 1e-5, "none")
    c = TrainConfig(model="m", train=[f], output_dir="o", finetune="lora").finalize(nl)
    assert (c.optimizer, c.lr) == ("adamw", 2e-4) and "fc1" in c.lora_targets
    llm = profiles.inspect(_llm_dir(tmp_path))
    c = TrainConfig(model="m", train=[f], output_dir="o").finalize(llm)
    assert (c.finetune, c.quant, c.batch_size * c.grad_accum, c.normalize_src) == ("lora", "4bit", 64, "default")
    with pytest.raises(ConfigError, match="only supported for causal"):
        TrainConfig(model="m", train=[f], output_dir="o", context_size=3).finalize(nl)
    with pytest.raises(ConfigError, match="requires --finetune lora"):
        TrainConfig(model="m", train=[f], output_dir="o", finetune="full", quant="4bit").finalize(nl)
    with pytest.raises(ConfigError, match="not supported"):
        TrainConfig(model="m", train=[f], output_dir="o", finetune="full").finalize(llm)
    with pytest.raises(ConfigError, match="FLORES"):
        TrainConfig(model="m", train=[f], output_dir="o", src_lang="Klingon").finalize(nl)


def test_recipes_load():
    assert {"llm-stage1", "llm-stage2", "nllb-full", "nllb-lora", "24gb-gpu"} <= set(list_recipes())
    for r in list_recipes():
        TrainConfig.from_dict(load_yaml(f"recipe:{r}"))


def test_cli_exit_codes(tmp_path, capsys):
    f = _tsv(tmp_path, "t.tsv", [["a", "b", "g", "1"]] * 3)
    nl = _nllb_dir(tmp_path)
    assert main(["train", "--model", nl, "--train", f, "--output-dir", str(tmp_path / "o"),
                 "--context-size", "2"]) == 2
    assert main(["train", "--model", nl, "--train", f, "--output-dir", str(tmp_path / "o"), "--src-lang",
                 "acm_Arab", "--tgt-lang", "eng_Latn", "--steps", "5", "--dry-run"]) == 0
    assert "[acm_Arab] a" in capsys.readouterr().out
    assert main(["train", "--model", nl, "--train", f, "--output-dir", "o", "--print-config"]) == 0
    assert "finetune: full" in capsys.readouterr().out
    assert main(["infer", "--list-languages", "iraq"]) == 0


def test_hub_tune_mt_checkpoint(tmp_path, monkeypatch):
    # a Hub repo holding tune_mt.json is downloaded and used like a local checkpoint; other Hub ids are untouched
    import huggingface_hub
    snap = _nllb_dir(tmp_path)
    (Path(snap) / "tune_mt.json").write_text(json.dumps({"profile": "nllb", "src_code": "arb_Arab"}))

    def fake_file(repo, filename, **kw):
        if repo != "user/released":
            raise FileNotFoundError(filename)
        return str(Path(snap) / filename)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_file)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: str(snap))
    info = profiles.inspect("user/released")
    assert info.model == str(snap) and info.tune_mt["src_code"] == "arb_Arab"
    assert profiles._hub_tune_mt_snapshot("user/base-model") is None
    assert profiles._hub_tune_mt_snapshot("./runs/x") is None
