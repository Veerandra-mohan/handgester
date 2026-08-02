import tkinter as tk
import sys

import config
from hand_tracker import ensure_model_available
from gui import GestureControllerApp


def main() -> None:
    """
    Entry point for the Gesture Game Controller desktop application.

    Execution order
    ---------------
    1. Verify (and optionally download) the MediaPipe model *before* the GUI
       opens, so any download progress is visible in the terminal and the
       Tkinter window is not blocked on network I/O.
    2. Create the Tkinter root window.
    3. Launch the application and enter the main event loop.
    """
    # Step 1 — ensure the hand-landmarker model is present on disk.
    try:
        ensure_model_available(config.MODEL_PATH)
    except Exception as exc:
        print(f"[app] Failed to obtain model file: {exc}", file=sys.stderr)
        sys.exit(1)

    # Step 2 — create Tk root.
    root = tk.Tk()

    # Step 3 — initialise and run the application.
    GestureControllerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
