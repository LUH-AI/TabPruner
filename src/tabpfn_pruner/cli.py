from __future__ import annotations
import builtins
import warnings
import logging
import os


class CLI:
    verbose: bool = True
    suppress_warnings: bool = True

    _original_print = builtins.print

    @classmethod
    def configure(
        cls,
        *,
        verbose: bool = True,
        suppress_warnings: bool = True,
        disable_analytics: bool = True,
    ) -> None:
        """Configure global CLI behaviour including verbosity, warning suppression, and analytics opt-out."""
        cls.verbose = verbose
        cls.suppress_warnings = suppress_warnings

        if suppress_warnings:
            warnings.filterwarnings(
                "ignore",
                message="Running on CPU with more than 200 samples may be slow.",
            )

        if disable_analytics:
            os.environ["ANALYTICS_DISABLED"] = "true"

        logging.getLogger("analytics").setLevel(logging.ERROR)
        logging.getLogger("analytics.consumer").setLevel(logging.ERROR)

    @classmethod
    def _patched_print(cls, *args, **kwargs) -> None:
        """Forward print arguments to the original print only when verbose mode is enabled."""
        if not cls.verbose:
            return
        cls._original_print(*args, **kwargs)


builtins.print = CLI._patched_print