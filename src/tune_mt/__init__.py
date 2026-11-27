"""tune-mt: fine-tune and run LLMs (LoRA / QLoRA) and NLLB (full or LoRA) for machine translation.

Library entry points (the CLI is a thin layer over these):

    import tune_mt as tm
    tm.train(tm.TrainConfig(...), resume=True)            # training, resumable
    tr = tm.Translator.load("runs/x/checkpoint-500")      # inference, model kept loaded
    tm.average_checkpoints([...], out="avg")              # checkpoint averaging
    tm.score({"sys": hyps}, [refs])                       # BLEU / chrF / chrF++ / TER
    tm.mbr.select([sysA, sysB, sysC])                     # MBR selection
"""

__version__ = "0.1.0"

from . import languages, mbr, normalize, profiles  # noqa: E402
from .average import average_checkpoints  # noqa: E402
from .config import InferConfig, TrainConfig  # noqa: E402
from .data import DataSource  # noqa: E402
from .errors import ConfigError, IncompatibleError, OutputExistsError, Preempted, TuneMTError  # noqa: E402
from .scoring import score  # noqa: E402


def train(cfg, resume=None, callbacks=()):
    """See tune_mt.trainer.train."""
    from .trainer import train as _train
    return _train(cfg, resume=resume, callbacks=callbacks)


def __getattr__(name):  # lazy: importing torch only when needed
    if name == "Translator":
        from .translator import Translator
        return Translator
    if name in ("Callback", "TrainResult"):
        from . import trainer
        return getattr(trainer, name)
    raise AttributeError(name)


__all__ = ["train", "Translator", "TrainConfig", "InferConfig", "DataSource", "average_checkpoints", "score",
           "mbr", "normalize", "profiles", "languages", "Callback", "TrainResult", "TuneMTError", "ConfigError",
           "IncompatibleError", "OutputExistsError", "Preempted"]
