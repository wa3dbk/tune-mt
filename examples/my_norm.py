"""A custom normalisation step for 07_normalization_custom.sh: any importable `str -> str` function works.
Use it as --normalize default,my_norm:unify_alef (with examples/ on PYTHONPATH)."""


def unify_alef(text: str) -> str:
    """Map hamzated alef forms and alef madda to bare alef."""
    return text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
