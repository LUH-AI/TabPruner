from __future__ import annotations
import builtins
import warnings


class CLI:
    """
    This class controls the console output
    """
    verbose: bool = True
    suppress_warnings: bool = True

    _original_print = builtins.print

    @classmethod
    def configure(cls, *, verbose: bool = True, suppress_warnings: bool = True) -> None:
        cls.verbose = verbose
        cls.suppress_warnings = suppress_warnings

        if suppress_warnings:
            warnings.filterwarnings(
                "ignore",
                message="Running on CPU with more than 200 samples may be slow.",
            )

    @classmethod
    def _patched_print(cls, *args, **kwargs) -> None:
        if not cls.verbose:
            return
        cls._original_print(*args, **kwargs)


builtins.print = CLI._patched_print