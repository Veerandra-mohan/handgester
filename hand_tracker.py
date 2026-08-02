import cv2
import os
import sys
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from typing import List, Dict, Any, Tuple


# ---------------------------------------------------------------------------
# Module-level helper — call this before constructing HandTracker so that
# the download, if needed, happens in the terminal before the GUI opens.
# ---------------------------------------------------------------------------

def ensure_model_available(model_path: str) -> None:
    """
    Checks whether the MediaPipe hand-landmarker model file is present and,
    if not, downloads it from the official Google Storage bucket with a simple
    progress indicator printed to stdout.

    Args:
        model_path: Absolute path where the model file should reside.
    """
    if os.path.exists(model_path):
        return  # Already present — nothing to do

    url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    print(f"[HandTracker] Model not found at:\n  {model_path}")
    print("[HandTracker] Downloading from Google Storage …")

    def _progress(block_count: int, block_size: int, total_size: int) -> None:
        downloaded = block_count * block_size
        if total_size > 0:
            pct = min(downloaded / total_size * 100, 100)
            sys.stdout.write(f"\r  {pct:5.1f}%  ({downloaded // 1024} KB)")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, model_path, reporthook=_progress)
    print("\n[HandTracker] Download complete.")


# ---------------------------------------------------------------------------
# Hand landmark connection pairs (used for drawing the skeleton overlay).
# ---------------------------------------------------------------------------

class HandTracker:
    """
    Wraps the MediaPipe Tasks HandLandmarker to detect hand landmarks.

    Design goal: completely *stateless* — `find_hands` returns its result
    object directly so callers control the data flow and there is no hidden
    shared mutable state between calls.
    """

    # 21-landmark connection pairs for skeleton rendering.
    CONNECTIONS: List[Tuple[int, int]] = [
        # Thumb
        (0, 1), (1, 2), (2, 3), (3, 4),
        # Index finger
        (0, 5), (5, 6), (6, 7), (7, 8),
        # Middle finger
        (9, 10), (10, 11), (11, 12),
        # Ring finger
        (13, 14), (14, 15), (15, 16),
        # Pinky
        (0, 17), (17, 18), (18, 19), (19, 20),
        # Palm MCP boundary
        (5, 9), (9, 13), (13, 17),
    ]

    # ------------------------------------------------------------------ init
    def __init__(self, model_path: str) -> None:
        """
        Initialise the HandLandmarker.  The model file must already exist
        (call `ensure_model_available` beforehand).

        Args:
            model_path: Absolute path to the hand_landmarker.task file.

        Raises:
            FileNotFoundError: If `model_path` does not exist.
            RuntimeError:      If the MediaPipe detector fails to initialise.
        """
        self.model_path = os.path.abspath(model_path)
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model not found: {self.model_path}\n"
                "Call ensure_model_available() before creating HandTracker."
            )

        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    # ---------------------------------------------------------------- detect
    def find_hands(
        self, frame: cv2.Mat, draw: bool = True
    ) -> Tuple[cv2.Mat, Any]:
        """
        Run MediaPipe hand detection on one BGR frame.

        Args:
            frame: BGR image (numpy ndarray).
            draw:  If True, draw the skeleton overlay onto `frame` in-place.

        Returns:
            (annotated_frame, results) — the results object is passed back
            to `get_landmarks` / `get_confidence` by the caller.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.detector.detect(mp_image)

        if draw and results.hand_landmarks:
            h, w, _ = frame.shape
            for hand_lms in results.hand_landmarks:
                # Build pixel-coordinate lookup
                pts: Dict[int, Tuple[int, int]] = {
                    idx: (int(lm.x * w), int(lm.y * h))
                    for idx, lm in enumerate(hand_lms)
                }
                # Draw skeleton lines
                for s, e in self.CONNECTIONS:
                    p1, p2 = pts.get(s), pts.get(e)
                    if p1 and p2:
                        cv2.line(frame, p1, p2, (0, 255, 0), 2)
                # Draw joint circles
                for pt in pts.values():
                    cv2.circle(frame, pt, 5, (0, 0, 255), cv2.FILLED)

        return frame, results

    # --------------------------------------------------------------- extract
    def get_landmarks(
        self, frame: cv2.Mat, results: Any
    ) -> List[Dict[str, Any]]:
        """
        Extract the 21 landmark pixel-coordinates from a detection result.

        Args:
            frame:   The frame whose dimensions are used to de-normalise
                     MediaPipe's [0, 1] coordinates.
            results: The object returned by `find_hands`.

        Returns:
            List of dicts with keys ``id``, ``x``, ``y``, ``z`` for each
            of the 21 landmarks, or an empty list if no hand was detected.
        """
        if not (results and results.hand_landmarks):
            return []

        h, w, _ = frame.shape
        first_hand = results.hand_landmarks[0]
        return [
            {
                "id": lm_id,
                "x": int(lm.x * w),
                "y": int(lm.y * h),
                "z": lm.z,
            }
            for lm_id, lm in enumerate(first_hand)
        ]

    # ----------------------------------------------------------- confidence
    def get_confidence(self, results: Any) -> float:
        """
        Return the handedness confidence of the first detected hand.

        Args:
            results: The object returned by `find_hands`.

        Returns:
            Float in [0.0, 1.0]; 0.0 if no hand was detected.
        """
        if results and results.handedness:
            return results.handedness[0][0].score
        return 0.0