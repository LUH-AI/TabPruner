from __future__ import annotations
import builtins

class CLI:
    """
    This class controls the console output
    """
    verbose: bool = True
    _original_print = builtins.print

    @classmethod
    def configure(cls, *, verbose: bool = True) -> None:
        cls.verbose = verbose

    @classmethod
    def _patched_print(cls, *args, **kwargs) -> None:
        if not cls.verbose:
            return
        cls._original_print(*args, **kwargs)


builtins.print = CLI._patched_print
