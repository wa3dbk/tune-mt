"""Text normalisation as a pipeline of named steps.

Spec syntax (CLI `--normalize`, YAML `normalize:`, `Pipeline.parse`), a comma-separated list read left to right:

    default                     the default pipeline: moses-punct,strip-nonprintable,nfkc
    none                        empty pipeline (no normalisation)
    moses-punct,nfkc            exactly these steps
    default,+arabic-light       append a step ("+" is optional)
    default,-moses-punct        remove a step
    default,mypkg.norm:fix      append a custom step: an importable `module:function` (str -> str)

Custom steps can also be registered from Python:

    import tune_mt as tm
    @tm.normalize.register("fix-alef")
    def fix_alef(s): return s.replace("أ", "ا")
"""

from __future__ import annotations

import importlib
import re
import sys
import unicodedata
from typing import Callable

from .errors import ConfigError

DEFAULT_STEPS = ("moses-punct", "strip-nonprintable", "nfkc")

_REGISTRY: dict[str, Callable[[], Callable[[str], str]]] = {}


def register(name: str):
    """Decorator: register `fn(str) -> str` as a step called `name`."""
    def deco(fn):
        _REGISTRY[name] = lambda: fn
        return fn
    return deco


def _register_factory(name):
    def deco(factory):
        _REGISTRY[name] = factory
        return factory
    return deco


@_register_factory("moses-punct")
def _moses_punct():
    from sacremoses import MosesPunctNormalizer
    mpn = MosesPunctNormalizer(lang="en")
    mpn.substitutions = [(re.compile(r), sub) for r, sub in mpn.substitutions]
    return mpn.normalize


_NONPRINT = None


@_register_factory("strip-nonprintable")
def _strip_nonprintable():
    global _NONPRINT
    if _NONPRINT is None:
        _NONPRINT = {
            ord(c): " "
            for c in (chr(i) for i in range(sys.maxunicode + 1))
            if unicodedata.category(c) in {"C", "Cc", "Cf", "Cs", "Co", "Cn"}
        }
    table = _NONPRINT
    return lambda s: s.translate(table)


@_register_factory("nfkc")
def _nfkc():
    return lambda s: unicodedata.normalize("NFKC", s)


@_register_factory("collapse-spaces")
def _collapse():
    return lambda s: " ".join(s.split())


_AR_DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # harakat, Quranic marks, tatweel


@_register_factory("arabic-light")
def _arabic_light():
    return lambda s: _AR_DIACRITICS.sub("", s)


@_register_factory("lowercase")
def _lower():
    return str.lower


def available() -> list[str]:
    return sorted(_REGISTRY)


def _make_step(name: str) -> Callable[[str], str]:
    if name in _REGISTRY:
        return _REGISTRY[name]()
    if ":" in name:
        mod, _, attr = name.partition(":")
        try:
            fn = getattr(importlib.import_module(mod), attr)
        except (ImportError, AttributeError) as e:
            raise ConfigError(f"normalisation step {name!r} cannot be imported: {e}") from e
        if not callable(fn):
            raise ConfigError(f"normalisation step {name!r} is not callable")
        return fn
    raise ConfigError(f"unknown normalisation step {name!r}; available: {', '.join(available())} "
                      f"or a custom 'module:function'")


class Pipeline:
    """An ordered list of steps; calling it applies them in order."""

    def __init__(self, steps=()):
        self.steps = list(steps)
        self._fns = [_make_step(s) for s in self.steps]

    @classmethod
    def parse(cls, spec) -> "Pipeline":
        if isinstance(spec, Pipeline):
            return spec
        if spec is None:
            spec = "default"
        tokens = spec if isinstance(spec, (list, tuple)) else [t.strip() for t in str(spec).split(",")]
        steps: list[str] = []
        for t in tokens:
            if not t:
                continue
            if t == "default":
                steps += [s for s in DEFAULT_STEPS if s not in steps]
            elif t == "none":
                steps = []
            elif t.startswith("-"):
                if t[1:] not in steps:
                    raise ConfigError(f"cannot remove {t[1:]!r}: not in the pipeline {steps}")
                steps.remove(t[1:])
            else:
                name = t[1:] if t.startswith("+") else t
                if name not in steps:
                    steps.append(name)
        return cls(steps)

    @property
    def spec(self) -> str:
        return ",".join(self.steps) if self.steps else "none"

    def __call__(self, text: str) -> str:
        for fn in self._fns:
            text = fn(text)
        return text

    def __bool__(self):
        return bool(self.steps)

    def __repr__(self):
        return f"Pipeline({self.spec})"
