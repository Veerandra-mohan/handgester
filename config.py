import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# MediaPipe hand landmarker model
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "hand_landmarker.task"))

# Persistent gesture database
GESTURES_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "gestures.json"))

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
CAMERA_WIDTH  = 640
CAMERA_HEIGHT = 480

# ---------------------------------------------------------------------------
# Detection quality gate
# ---------------------------------------------------------------------------
# Frames whose MediaPipe handedness confidence falls below this value are
# discarded before gesture matching runs.
MIN_DETECTION_CONFIDENCE = 0.7

# ---------------------------------------------------------------------------
# Gesture matching
# ---------------------------------------------------------------------------
# Default average-distance threshold for accepting a match (0.0–1.0).
# The blended metric uses normalised coordinate + angle distances; values
# around 0.20 give good accuracy / sensitivity balance.
DEFAULT_THRESHOLD = 0.20

# ---------------------------------------------------------------------------
# Temporal smoothing
# ---------------------------------------------------------------------------
# Number of consecutive frames held in the vote buffer.
TEMPORAL_BUFFER_SIZE = 5

# Minimum votes in the buffer required to confirm a gesture as active.
# Must be <= TEMPORAL_BUFFER_SIZE.
TEMPORAL_MIN_VOTES = 3
