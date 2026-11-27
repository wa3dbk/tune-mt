"""Exceptions; the CLI maps each one to an exit code."""


class TuneMTError(Exception):
    exit_code = 1


class ConfigError(TuneMTError):
    """Bad or inconsistent options. Raised before any weights are loaded."""
    exit_code = 2


class OutputExistsError(TuneMTError):
    exit_code = 3


class IncompatibleError(TuneMTError):
    """The model / profile cannot do what was asked (e.g. beam search on a 4-bit Gemma 3)."""
    exit_code = 4


class Preempted(TuneMTError):
    """Training received SIGTERM/SIGUSR1, saved `last/` and stopped. Resubmit with --resume."""
    exit_code = 75
