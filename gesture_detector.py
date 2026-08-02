from typing import Dict, List, Any


class GestureDetector:
    """
    Rule-based gesture classifier using MediaPipe landmark geometry.

    Recognises five built-in hand shapes without any machine learning:
        OPEN_HAND, FIST, POINT, PEACE, UNKNOWN

    Usage as a pre-filter
    ---------------------
    Call ``is_hand_visible(landmarks)`` before running the more expensive
    template-matching pipeline in GestureManager to skip frames where the
    hand is absent or the pose is clearly degenerate.
    """

    def __init__(self) -> None:
        pass

    # ------------------------------------------------------------------ guard
    def is_hand_visible(self, landmarks: List[Dict[str, Any]]) -> bool:
        """
        Lightweight sanity-check: returns True when a plausible 21-landmark
        hand is present and the wrist-to-MCP distance is non-zero.

        This is intended as a fast early-exit before gesture matching or
        before calling get_finger_states().

        Args:
            landmarks: List of dicts from HandTracker.get_landmarks().

        Returns:
            True if the hand appears valid, False otherwise.
        """
        if not landmarks or len(landmarks) < 21:
            return False

        # The wrist (0) and index MCP (5) should not be at the exact same pixel.
        dx = landmarks[5]["x"] - landmarks[0]["x"]
        dy = landmarks[5]["y"] - landmarks[0]["y"]
        return (dx * dx + dy * dy) > 4  # at least 2 pixels apart

    # --------------------------------------------------------------- state
    def get_finger_states(
        self, landmarks: List[Dict[str, Any]]
    ) -> Dict[str, bool]:
        """
        Determine whether each finger is open (True) or closed (False).

        Uses tip-vs-PIP Y-comparison for the four non-thumb fingers, and a
        lateral X-comparison (hand-side-aware) for the thumb.

        Args:
            landmarks: 21 landmark dicts with keys ``id``, ``x``, ``y``.

        Returns:
            Dict with keys ``thumb``, ``index``, ``middle``, ``ring``, ``pinky``,
            or an empty dict if the input is invalid.
        """
        if not landmarks or len(landmarks) < 21:
            return {}

        states: Dict[str, bool] = {}

        # --- Thumb ---
        # Determine which side of the palm the thumb is on.
        # Landmark 5 = Index MCP, landmark 17 = Pinky MCP.
        is_index_left = landmarks[5]["x"] < landmarks[17]["x"]

        if is_index_left:
            # Thumb on the left → open when tip is further left than IP joint
            states["thumb"] = landmarks[4]["x"] < landmarks[3]["x"]
        else:
            # Thumb on the right → open when tip is further right than IP joint
            states["thumb"] = landmarks[4]["x"] > landmarks[3]["x"]

        # --- Four fingers: tip Y < PIP Y means finger is extended ---
        states["index"]  = landmarks[8]["y"]  < landmarks[6]["y"]
        states["middle"] = landmarks[12]["y"] < landmarks[10]["y"]
        states["ring"]   = landmarks[16]["y"] < landmarks[14]["y"]
        states["pinky"]  = landmarks[20]["y"] < landmarks[18]["y"]

        return states

    # ------------------------------------------------------------ classify
    def detect_gesture(self, landmarks: List[Dict[str, Any]]) -> str:
        """
        Classify the hand pose into one of five built-in gesture names.

        Args:
            landmarks: 21 landmark dicts from HandTracker.get_landmarks().

        Returns:
            One of: ``"OPEN_HAND"``, ``"FIST"``, ``"POINT"``, ``"PEACE"``,
            or ``"UNKNOWN"``.
        """
        states = self.get_finger_states(landmarks)
        if not states:
            return "UNKNOWN"

        t = states["thumb"]
        i = states["index"]
        m = states["middle"]
        r = states["ring"]
        p = states["pinky"]

        if t and i and m and r and p:
            return "OPEN_HAND"

        if not t and not i and not m and not r and not p:
            return "FIST"

        # POINT: index extended, rest closed (thumb ignored for robustness)
        if i and not m and not r and not p:
            return "POINT"

        # PEACE: index + middle extended, ring + pinky closed (thumb ignored)
        if i and m and not r and not p:
            return "PEACE"

        return "UNKNOWN"
