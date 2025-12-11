from __future__ import annotations

import builtins
import io
import sys
import threading
from typing import Callable


class Tee(io.TextIOBase):
    def __init__(self, *streams: io.TextIOBase) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for s in self.streams:
            s.write(data)
        for s in self.streams:
            s.flush()
        return len(data)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


class CLI:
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

    @classmethod
    def keyboard_monitor(cls, stop_callback: Callable[[], None]) -> None:
        for line in sys.stdin:
            if line.strip().lower() == "q":
                try:
                    cls._patched_print(
                        "[CLI] 'q' erkannt - Pruning wirklich beenden? (y/n): ",
                        end="",
                        flush=True,
                    )

                    confirm = sys.stdin.readline()
                    if not confirm:
                        cls._patched_print("[CLI] Keine Eingabe erkannt - Pipeline läuft weiter.")
                        continue

                    confirm_str = confirm.strip().lower()
                    if confirm_str == "y":
                        cls._patched_print("[CLI] Abbruch bestätigt. Beende nach aktueller Iteration.")
                        stop_callback()
                        break
                    elif confirm_str == "n":
                        cls._patched_print("[CLI] Abbruch verworfen. Pipeline läuft weiter.")
                        continue
                    else:
                        cls._patched_print(
                            f"[CLI] Eingabe '{confirm_str}' nicht verstanden - "
                            "Pipeline läuft weiter."
                        )
                        continue
                except Exception as e:
                    cls._patched_print(f"[CLI] Fehler bei der Bestätigungseingabe: {e}")
                    continue

    @classmethod
    def start_keyboard_monitor(cls, stop_callback: Callable[[], None]) -> threading.Thread:
        t = threading.Thread(
            target=cls.keyboard_monitor,
            args=(stop_callback,),
            daemon=True,
        )
        t.start()
        return t


builtins.print = CLI._patched_print
