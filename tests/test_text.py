"""CPU tests: languages, normalisation, prompts, context (no torch needed)."""
import pytest

from tune_mt import languages
from tune_mt.context import infer_context, train_context
from tune_mt.errors import ConfigError
from tune_mt.normalize import DEFAULT_STEPS, Pipeline, register
from tune_mt.prompts import DEFAULT_TEMPLATE, build_messages, flatten_generation, load_template


def test_language_resolution():
    assert languages.resolve("Arabic", "seq2seq") == ("Arabic", "arb_Arab")
    assert languages.resolve("Iraqi Arabic", "causal") == ("Iraqi Arabic", "acm_Arab")
    assert languages.resolve("eng_Latn", "causal") == ("English", "eng_Latn")
    assert languages.resolve("Baghdadi Arabic", "causal") == ("Baghdadi Arabic", None)
    assert languages.resolve("Baghdadi Arabic", "seq2seq", code="acm_Arab") == ("Baghdadi Arabic", "acm_Arab")
    with pytest.raises(ConfigError, match="FLORES"):
        languages.resolve("Baghdadi Arabic", "seq2seq")
    assert len(languages.FLORES200) == 202


def test_normalize_specs():
    assert Pipeline.parse("default").steps == list(DEFAULT_STEPS)
    assert Pipeline.parse("none").steps == []
    assert Pipeline.parse("default,+arabic-light").steps == list(DEFAULT_STEPS) + ["arabic-light"]
    assert Pipeline.parse("default,-moses-punct").steps == ["strip-nonprintable", "nfkc"]
    assert Pipeline.parse("nfkc,collapse-spaces")("ﾃｽﾄ  a") == "テスト a"
    assert Pipeline.parse("arabic-light")("مَرْحَبـــا") == "مرحبا"
    with pytest.raises(ConfigError):
        Pipeline.parse("no-such-step")
    with pytest.raises(ConfigError):
        Pipeline.parse("default,-lowercase")


def test_normalize_custom_steps():
    @register("test-upper")
    def up(s):
        return s.upper()
    assert Pipeline.parse("test-upper")("ab") == "AB"
    assert Pipeline.parse("os.path:basename")("a/b") == "b"  # module:function


def test_default_pipeline_matches_legacy_preprocessor():
    import re, sys, unicodedata
    from sacremoses import MosesPunctNormalizer
    mpn = MosesPunctNormalizer(lang="en")
    mpn.substitutions = [(re.compile(r), sub) for r, sub in mpn.substitutions]
    npm = {ord(c): " " for c in (chr(i) for i in range(sys.maxunicode + 1))
           if unicodedata.category(c) in {"C", "Cc", "Cf", "Cs", "Co", "Cn"}}
    legacy = lambda t: unicodedata.normalize("NFKC", mpn.normalize(t).translate(npm))
    p = Pipeline.parse("default")
    for t in ["«مرحبا»  ،  كيف الحال؟", "He said: “hello”​ ...", "ﻻ ﺃﺩﺭﻱ"]:
        assert p(t) == legacy(t)


def test_prompt_template():
    m = build_messages("س", "Arabic", "English", DEFAULT_TEMPLATE)
    assert m[0]["content"].startswith("You are a careful translator between Arabic and English.")
    assert m[1]["content"] == "Translate the following Arabic text into English:\nس"
    m = build_messages("ج", "Arabic", "English", DEFAULT_TEMPLATE, context=["a", "b"], separator=" || ")
    assert "Context:\na || b\n\n" in m[1]["content"] and m[1]["content"].endswith("\nج")


def test_prompt_file(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("system: ''\nuser: 'From {src_lang} to {tgt_lang}: {source}'\n")
    tpl = load_template(str(f))
    m = build_messages("x", "A", "B", tpl)
    assert m == [{"role": "user", "content": "From A to B: x"}]  # empty system -> no system message
    f.write_text("user: 'no source slot'\n")
    with pytest.raises(ConfigError):
        load_template(str(f))


def test_flatten_generation():
    assert flatten_generation("Hello there.\n\nNote: this is informal.") == "Hello there."
    assert flatten_generation("  a\nb\tc  ") == "a b c"
    assert flatten_generation("") == ""


def test_context():
    run_start = [0, 0, 0, 3, 3]
    assert list(train_context(2, 5, run_start)) == [0, 1]
    assert list(train_context(4, 1, run_start)) == [3]
    assert list(train_context(4, 0, run_start)) == []
    lines = ["a", "", "b", "c", "d"]
    groups = ["g", "g", "g", "h", "h"]
    assert infer_context(2, lines, groups, 5) == ["a"]          # blank lines skipped
    assert infer_context(4, lines, groups, 5) == ["c"]          # never crosses groups
    assert infer_context(4, lines, None, 2) == ["b", "c"]
