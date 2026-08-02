import sys
from typing import Any, Optional, Set

from pynput.keyboard import Key, Controller


class KeyboardMapper:
    """
    Stateful keyboard simulator using pynput.

    Only fires OS-level press/release events when the *target key changes*,
    preventing input-buffer flooding at high frame rates.

    Supported key strings (case-insensitive)
    -----------------------------------------
    Character keys : a–z, 0–9 (single character)
    Special keys   : space, enter, up, down, left, right,
                     shift, ctrl, alt, esc, tab,
                     f1 … f12
    """

    # Pre-built lookup for special named keys
    _SPECIAL: dict = {
        "space":  Key.space,
        "enter":  Key.enter,
        "up":     Key.up,
        "down":   Key.down,
        "left":   Key.left,
        "right":  Key.right,
        "shift":  Key.shift,
        "ctrl":   Key.ctrl,
        "alt":    Key.alt,
        "esc":    Key.esc,
        "tab":    Key.tab,
        **{f"f{n}": getattr(Key, f"f{n}") for n in range(1, 13)},
    }

    def __init__(self) -> None:
        self.keyboard = Controller()
        self.pressed_keys: Set[Any] = set()

    # ---------------------------------------------------------- helpers
    def _get_key_object(self, key_str: str) -> Optional[Any]:
        """
        Convert a key-name string to a pynput Key or character.

        Returns:
            A pynput Key, a single lowercase character string, or None if
            the key name cannot be resolved (with a warning printed).
        """
        if not key_str:
            return None

        normalised = key_str.strip().lower()

        # 1. Check special-key lookup table
        if normalised in self._SPECIAL:
            return self._SPECIAL[normalised]

        # 2. Single printable character
        if len(normalised) == 1:
            return normalised

        # 3. Unknown — warn so the user knows the binding will not fire
        print(
            f"[KeyboardMapper] Warning: unknown key name '{key_str}'. "
            "Check the Mapped Key field.",
            file=sys.stderr,
        )
        return None

    # ---------------------------------------------------------- public API
    def update_keys(self, active_key_str: Optional[str]) -> None:
        """
        Press `active_key_str` and release any previously held keys.

        Calling with ``None`` releases all held keys.

        Args:
            active_key_str: Key name to hold, or None to release all.
        """
        target = (
            self._get_key_object(active_key_str) if active_key_str else None
        )

        # Release keys that are no longer needed
        for k in list(self.pressed_keys):
            if k != target:
                try:
                    self.keyboard.release(k)
                except Exception as exc:
                    print(f"[KeyboardMapper] Error releasing {k}: {exc}", file=sys.stderr)
                self.pressed_keys.discard(k)

        # Press target if not already held
        if target is not None and target not in self.pressed_keys:
            try:
                self.keyboard.press(target)
                self.pressed_keys.add(target)
            except Exception as exc:
                print(f"[KeyboardMapper] Error pressing {target}: {exc}", file=sys.stderr)

    def release_all(self) -> None:
        """Release every currently held key."""
        self.update_keys(None)
