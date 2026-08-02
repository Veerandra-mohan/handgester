import cv2
import config


class Camera:
    """
    Wrapper around OpenCV VideoCapture.

    Captures frames at CAMERA_WIDTH × CAMERA_HEIGHT (defined in config)
    for consistent input to MediaPipe and minimal CPU resize overhead.
    """

    def __init__(self, camera_index: int = config.CAMERA_INDEX) -> None:
        """
        Opens the specified webcam and configures its resolution.

        Args:
            camera_index: Device index (default 0 = built-in webcam).

        Raises:
            IOError: If the camera cannot be opened.
        """
        self.camera_index = camera_index
        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            raise IOError(
                f"Could not open video device at index {self.camera_index}"
            )

        # Fix resolution for consistent landmark pixel coordinates and lower
        # memory bandwidth when copying frames to the worker queue.
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

    # ------------------------------------------------------------------
    def read_frame(self):
        """
        Read one frame from the webcam.

        Returns:
            tuple[bool, np.ndarray | None]: (success, BGR frame).
        """
        if not self.cap.isOpened():
            return False, None
        return self.cap.read()

    # ------------------------------------------------------------------
    def release(self) -> None:
        """Release the VideoCapture handle."""
        if self.cap.isOpened():
            self.cap.release()

    def __del__(self) -> None:
        self.release()
