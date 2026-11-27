"""Prompt templates for causal LLMs.

A template has three strings with the slots {src_lang}, {tgt_lang}, {source}, {context}:
  system             the system message
  user               the user message without context
  user_with_context  the user message when previous sentences are given as context

The built-in `default` template is generic: the language names are filled in from --src-lang / --tgt-lang.
"""

from __future__ import annotations

from pathlib import Path

from .errors import ConfigError

DEFAULT_TEMPLATE = {
    "system": (
        "You are a careful translator between {src_lang} and {tgt_lang}. "
        "Translate the user's text exactly, preserving meaning, register, and "
        "named entities. Output only the translation, with no explanation."
    ),
    "user": "Translate the following {src_lang} text into {tgt_lang}:\n{source}",
    "user_with_context": (
        "The following are prior {src_lang} sentences, provided only as "
        "conversation context. Do NOT translate them.\n\n"
        "Context:\n{context}\n\n"
        "Now translate ONLY this single {src_lang} sentence into "
        "{tgt_lang}. Output only the translation on one line, with no "
        "explanation and no quoting of the context:\n{source}"
    ),
}

BUILTIN = {"default": DEFAULT_TEMPLATE}

# Qwen2.5-Instruct's ChatML; installed when a tokenizer ships without a chat template.
CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def load_template(spec) -> dict:
    """`spec`: a built-in name, a path to a YAML file, or an already-loaded dict."""
    if isinstance(spec, dict):
        tpl = dict(spec)
    elif spec is None or spec in BUILTIN:
        tpl = dict(BUILTIN[spec or "default"])
    elif Path(str(spec)).is_file():
        import yaml
        tpl = yaml.safe_load(Path(spec).read_text(encoding="utf-8")) or {}
    else:
        raise ConfigError(f"--prompt {spec!r}: neither a built-in template ({', '.join(BUILTIN)}) nor a file")
    missing = [k for k in ("system", "user", "user_with_context") if k not in tpl]
    if missing:
        # fall back to the default for missing parts so a file may override only `system`
        for k in missing:
            tpl[k] = DEFAULT_TEMPLATE[k]
    for k in ("user", "user_with_context"):
        if "{source}" not in tpl[k]:
            raise ConfigError(f"prompt template {k!r} must contain {{source}}")
    if "{context}" not in tpl["user_with_context"]:
        raise ConfigError("prompt template 'user_with_context' must contain {context}")
    return {k: tpl[k] for k in ("system", "user", "user_with_context")}


def _fmt(s, **kw):
    # str.format but tolerant of literal braces in user templates: only known slots are replaced
    for k, v in kw.items():
        s = s.replace("{" + k + "}", v)
    return s


def build_messages(source: str, src_lang: str, tgt_lang: str, template: dict,
                   context: list[str] | None = None, separator: str = "\n") -> list[dict]:
    kw = dict(src_lang=src_lang, tgt_lang=tgt_lang, source=source)
    if context:
        user = _fmt(template["user_with_context"], context=separator.join(context), **kw)
    else:
        user = _fmt(template["user"], **kw)
    msgs = []
    system = _fmt(template["system"], **kw)
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return msgs


def ensure_chat_template(tokenizer, fallback=CHATML_TEMPLATE):
    if getattr(tokenizer, "chat_template", None) or fallback is None:
        return False
    tokenizer.chat_template = fallback
    return True


def render(tokenizer, messages, chat_template_kwargs=None) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         **(chat_template_kwargs or {}))


def flatten_generation(text: str) -> str:
    """Collapse a generation to one line. If the model answered in several paragraphs (a translation plus a
    note, or a preamble plus the translation), keep the shortest non-empty block."""
    text = text.strip()
    if not text:
        return ""
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    pick = min(blocks, key=len) if len(blocks) > 1 else blocks[0]
    pick = pick.replace("\n", " ").replace("\t", " ")
    return " ".join(pick.split())
