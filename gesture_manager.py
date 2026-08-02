import json
import math
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import config


class GestureManager:
    """
    Manages loading, saving, and matching custom hand gestures.

    Matching algorithm
    ------------------
    Each saved gesture stores two representations:

    1. **Normalised landmark coordinates** — translation-invariant (wrist at
       origin) and scale-invariant (divided by wrist→index-MCP distance).

    2. **Joint angle feature vector** — 15 angles computed from consecutive
       landmark triplets along each finger.  Angles are computed from the
       *normalised* coordinates, making them invariant to wrist rotation and
       global hand scale.

    The final distance is a weighted blend:
        distance = 0.6 × angle_distance + 0.4 × coordinate_distance

    Both sub-distances are normalised to the [0, 1] range before blending,
    so the existing threshold slider (default 0.20) works unchanged.
    """

    # ------------------------------------------------------------------
    # Joint triplets used to compute angles.
    # Each tuple (a, b, c) defines the angle at landmark b.
    # ------------------------------------------------------------------
    JOINT_TRIPLETS: List[Tuple[int, int, int]] = [
        # Thumb
        (0, 1, 2), (1, 2, 3), (2, 3, 4),
        # Index finger
        (0, 5, 6), (5, 6, 7), (6, 7, 8),
        # Middle finger
        (0, 9, 10), (9, 10, 11), (10, 11, 12),
        # Ring finger
        (0, 13, 14), (13, 14, 15), (14, 15, 16),
        # Pinky
        (0, 17, 18), (17, 18, 19), (18, 19, 20),
    ]

    # Blend weights — must sum to 1.0.
    _ANGLE_WEIGHT = 0.6
    _COORD_WEIGHT = 0.4

    # ---------------------------------------------------------------- init
    def __init__(self, gestures_file: str = config.GESTURES_FILE) -> None:
        self.gestures_file = gestures_file
        self.gestures: List[Dict[str, Any]] = []
        self.load_gestures()

    # ------------------------------------------------------------ I/O helpers
    def load_gestures(self) -> None:
        """Load gestures from the JSON database and rebuild runtime caches."""
        if not os.path.exists(self.gestures_file):
            self.gestures = []
            return

        try:
            with open(self.gestures_file, "r") as f:
                data = json.load(f)
            self.gestures = data.get("gestures", [])
        except (json.JSONDecodeError, IOError) as exc:
            print(f"[GestureManager] Error loading gestures: {exc}")
            self.gestures = []
            return

        # Rebuild runtime caches and migrate old entries that lack angle_features.
        needs_save = False
        for gesture in self.gestures:
            self._build_runtime_cache(gesture)
            if "angle_features" not in gesture:
                # Migration: compute from stored (already-normalised) landmarks.
                gesture["angle_features"] = self.compute_angle_features(
                    gesture["landmarks"]
                )
                gesture["_angle_features"] = gesture["angle_features"]
                needs_save = True

        if needs_save:
            self.save_gestures()

    def save_gestures(self) -> bool:
        """
        Persist the current gesture list to JSON.
        Runtime-only fields (keys starting with ``_``) are stripped before
        writing so the file stays clean and human-readable.
        """
        def _strip_runtime(g: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in g.items() if not k.startswith("_")}

        try:
            with open(self.gestures_file, "w") as f:
                json.dump(
                    {"gestures": [_strip_runtime(g) for g in self.gestures]},
                    f,
                    indent=4,
                )
            return True
        except IOError as exc:
            print(f"[GestureManager] Error saving gestures: {exc}")
            return False

    # --------------------------------------------------- normalisation / CV
    def normalize_landmarks(
        self, landmarks: List[Dict[str, Any]]
    ) -> List[Dict[str, float]]:
        """
        Make landmarks translation- and scale-invariant.

        Steps
        -----
        1. Translate so that wrist (landmark 0) is at the origin.
        2. Divide by the Euclidean distance wrist → index MCP (landmark 5).

        Returns an empty list if the hand pose is degenerate (scale ≈ 0).
        """
        if not landmarks or len(landmarks) < 21:
            return []

        wx, wy = landmarks[0]["x"], landmarks[0]["y"]
        dx = landmarks[5]["x"] - wx
        dy = landmarks[5]["y"] - wy
        scale = math.hypot(dx, dy)

        # Guard against degenerate poses (collapsed / occluded wrist)
        if scale < 1e-6:
            return []

        return [
            {"id": lm["id"], "x": (lm["x"] - wx) / scale, "y": (lm["y"] - wy) / scale}
            for lm in landmarks
        ]

    def compute_angle_features(
        self, normalized_lms: List[Dict[str, float]]
    ) -> List[float]:
        """
        Compute 15 joint angles (in radians) from *normalised* landmarks.

        Each angle is the signed angle at landmark ``b`` formed by the two
        vectors (b→a) and (b→c), folded into [-π, π].  Dividing by π
        normalises the values to [-1, 1].

        Rotation-invariance property: because the landmarks are already
        normalised relative to the wrist→MCP axis, in-plane wrist rotation
        only shifts all angles by the same constant — and that constant cancels
        when differences are taken during matching.

        Returns an empty list if fewer than 21 landmarks are supplied.
        """
        if not normalized_lms or len(normalized_lms) < 21:
            return []

        pts = {lm["id"]: (lm["x"], lm["y"]) for lm in normalized_lms}
        angles: List[float] = []

        for a_id, b_id, c_id in self.JOINT_TRIPLETS:
            ax, ay = pts[a_id]
            bx, by = pts[b_id]
            cx, cy = pts[c_id]

            # Vectors from joint b to a and b to c
            v1x, v1y = ax - bx, ay - by
            v2x, v2y = cx - bx, cy - by

            # atan2 gives the signed angle of each vector; the difference is
            # the angle at b, independent of the vectors' individual directions.
            angle = math.atan2(v2y, v2x) - math.atan2(v1y, v1x)

            # Fold into [-π, π]
            if angle > math.pi:
                angle -= 2 * math.pi
            elif angle < -math.pi:
                angle += 2 * math.pi

            angles.append(angle)

        return angles

    # -------------------------------------------------- runtime cache builder
    def _build_runtime_cache(self, gesture: Dict[str, Any]) -> None:
        """
        Attach runtime-only lookup structures to a gesture dict.
        These are stripped before JSON serialisation.
        """
        # O(1) landmark lookup by id (avoids linear scan during matching)
        gesture["_lm_index"] = {lm["id"]: lm for lm in gesture["landmarks"]}

        # Use pre-stored angle features if present; otherwise compute them.
        gesture["_angle_features"] = gesture.get(
            "angle_features",
            self.compute_angle_features(gesture["landmarks"]),
        )

    # --------------------------------------------------- CRUD
    def add_gesture(
        self,
        name: str,
        key: str,
        landmarks: List[Dict[str, Any]],
    ) -> bool:
        """
        Normalise, compute features, and save a new gesture template.

        Overwrites any existing gesture with the same name (case-insensitive).

        Returns:
            True on success, False if the landmarks were invalid or saving failed.
        """
        normalized = self.normalize_landmarks(landmarks)
        if not normalized:
            return False

        angle_features = self.compute_angle_features(normalized)

        # Overwrite any existing gesture with the same name
        self.gestures = [
            g for g in self.gestures if g["name"].lower() != name.lower()
        ]

        new_gesture: Dict[str, Any] = {
            "name": name,
            "key": key,
            "landmarks": normalized,
            "angle_features": angle_features,
        }
        self._build_runtime_cache(new_gesture)
        self.gestures.append(new_gesture)
        return self.save_gestures()

    def delete_gesture(self, name: str) -> bool:
        """
        Delete a gesture by name (case-insensitive).

        Returns:
            True if the gesture was found, deleted, and the file saved.
        """
        before = len(self.gestures)
        self.gestures = [
            g for g in self.gestures if g["name"].lower() != name.lower()
        ]
        return self.save_gestures() if len(self.gestures) < before else False

    # --------------------------------------------------- matching
    def _compute_coord_distance(
        self,
        normalized_live: List[Dict[str, float]],
        gesture: Dict[str, Any],
    ) -> float:
        """
        Average Euclidean distance between normalised live and saved landmarks.
        Returns float('inf') if no landmarks can be compared.
        """
        saved_index = gesture["_lm_index"]
        total, count = 0.0, 0
        for lm in normalized_live:
            saved = saved_index.get(lm["id"])
            if saved:
                total += math.hypot(lm["x"] - saved["x"], lm["y"] - saved["y"])
                count += 1
        return total / count if count else float("inf")

    def _compute_angle_distance(
        self,
        live_angles: List[float],
        gesture: Dict[str, Any],
    ) -> float:
        """
        Average absolute angular difference between live and saved angle vectors,
        normalised to [0, 1] by dividing by π.  Handles wraparound correctly.

        Returns float('inf') if angle features are unavailable.
        """
        saved_angles = gesture.get("_angle_features", [])
        if not live_angles or not saved_angles:
            return float("inf")

        n = min(len(live_angles), len(saved_angles))
        diffs: List[float] = []
        for i in range(n):
            d = abs(live_angles[i] - saved_angles[i])
            # Fold into [0, π] (maximum meaningful angular difference)
            if d > math.pi:
                d = 2 * math.pi - d
            diffs.append(d / math.pi)  # normalise to [0, 1]

        return sum(diffs) / len(diffs) if diffs else float("inf")

    def match_gesture(
        self,
        landmarks: List[Dict[str, Any]],
        threshold: float,
    ) -> Tuple[Optional[str], Optional[str], float]:
        """
        Find the best-matching saved gesture for the given live landmarks.

        Distance metric
        ---------------
        ``distance = 0.6 × angle_distance + 0.4 × coord_distance``

        Both sub-distances are normalised to [0, 1].  If a gesture has no
        stored angle features (legacy), pure coordinate distance is used.

        Args:
            landmarks: Un-normalised live landmark list from HandTracker.
            threshold: Maximum blended distance to accept a match.

        Returns:
            ``(name, key, distance)`` of the closest gesture if distance ≤
            threshold, otherwise ``(None, None, distance)``.
        """
        normalized_live = self.normalize_landmarks(landmarks)
        if not normalized_live or not self.gestures:
            return None, None, float("inf")

        live_angles = self.compute_angle_features(normalized_live)

        best_name: Optional[str] = None
        best_key:  Optional[str] = None
        min_dist = float("inf")

        for gesture in self.gestures:
            angle_dist = self._compute_angle_distance(live_angles, gesture)
            coord_dist = self._compute_coord_distance(normalized_live, gesture)

            if angle_dist == float("inf"):
                # Fallback: gesture has no angle features (should not happen
                # after migration, but kept for defensive robustness)
                dist = coord_dist
            else:
                dist = (
                    self._ANGLE_WEIGHT * angle_dist
                    + self._COORD_WEIGHT * coord_dist
                )

            if dist < min_dist:
                min_dist = dist
                best_name = gesture["name"]
                best_key  = gesture["key"]

        if min_dist <= threshold:
            return best_name, best_key, min_dist

        return None, None, min_dist
