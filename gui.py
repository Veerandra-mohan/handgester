import collections
import queue
import sys
import threading
import time
import tkinter as tk
from collections import Counter
from tkinter import messagebox, ttk
from typing import Any, Dict, List, Optional

import cv2
from PIL import Image, ImageTk

import config
from camera import Camera
from gesture_detector import GestureDetector
from gesture_manager import GestureManager
from hand_tracker import HandTracker
from keyboard_mapper import KeyboardMapper


# ============================================================================
#  Background worker thread
# ============================================================================

class CVWorker(threading.Thread):
    """
    Dedicated daemon thread for all computer-vision work.

    Responsibilities
    ----------------
    - Read frames from the webcam (Camera)
    - Run MediaPipe hand detection (HandTracker)
    - Gate processing on MediaPipe confidence score
    - Use GestureDetector as a lightweight pre-filter
    - Run template matching (GestureManager)
    - Apply temporal vote buffer to suppress single-frame flicker
    - Convert frame to RGB *before* placing it on the queue so the
      main thread only needs to call Image.fromarray() — no extra copy
    """

    def __init__(
        self,
        tracker: HandTracker,
        gesture_manager: GestureManager,
        gesture_detector: GestureDetector,
        result_queue: "queue.Queue[Dict[str, Any]]",
        app_state: Dict[str, Any],
    ) -> None:
        super().__init__()
        self.tracker          = tracker
        self.gesture_manager  = gesture_manager
        self.gesture_detector = gesture_detector
        self.result_queue     = result_queue
        self.app_state        = app_state
        self.daemon           = True  # exits automatically when main thread exits

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        """Main worker loop — runs until app_state['running'] is False."""

        # Open the camera inside the thread so any error is caught cleanly.
        camera: Optional[Camera] = None
        try:
            camera = Camera(config.CAMERA_INDEX)
        except Exception as exc:
            self.result_queue.put({"error": f"Could not open webcam: {exc}"})
            return

        # Rolling buffer for temporal smoothing.
        gesture_buffer: collections.deque = collections.deque(
            maxlen=config.TEMPORAL_BUFFER_SIZE
        )

        while self.app_state.get("running", False):
            ret, frame = camera.read_frame()
            if not ret:
                self.result_queue.put({"error": "Failed to capture frame from webcam"})
                break

            # --- 1. Mirror for natural interaction ---------------------------
            frame = cv2.flip(frame, 1)

            # --- 2. Stateless landmark detection -----------------------------
            frame, results = self.tracker.find_hands(frame, draw=True)

            # --- 3. Confidence gate ------------------------------------------
            confidence = self.tracker.get_confidence(results)
            landmarks: List[Dict[str, Any]] = []

            if confidence >= config.MIN_DETECTION_CONFIDENCE:
                landmarks = self.tracker.get_landmarks(frame, results)

            # --- 4. Lightweight pre-filter (GestureDetector) -----------------
            # Only run the template matcher when the hand is clearly visible.
            active_gesture: Optional[str] = None
            active_key:     Optional[str] = None
            distance: float = float("inf")

            if landmarks and self.gesture_detector.is_hand_visible(landmarks):
                threshold = self.app_state.get("threshold", config.DEFAULT_THRESHOLD)
                active_gesture, active_key, distance = self.gesture_manager.match_gesture(
                    landmarks, threshold=threshold
                )

            # --- 5. Temporal vote buffer -------------------------------------
            # Append current detection and count votes in the rolling window.
            gesture_buffer.append((active_gesture, active_key))
            names_in_buffer = [g[0] for g in gesture_buffer]
            top_name, vote_count = Counter(names_in_buffer).most_common(1)[0]

            stable_gesture: Optional[str] = None
            stable_key:     Optional[str] = None

            if (
                vote_count >= config.TEMPORAL_MIN_VOTES
                and top_name is not None
            ):
                stable_gesture = top_name
                # Use the most recent key associated with the winning gesture name
                for name, key in reversed(gesture_buffer):
                    if name == top_name:
                        stable_key = key
                        break

            # --- 6. Convert BGR → RGB inside thread --------------------------
            # Saves one cv2.cvtColor call on the main thread.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # --- 7. Drop stale frame if consumer is lagging ------------------
            if self.result_queue.full():
                try:
                    self.result_queue.get_nowait()
                except queue.Empty:
                    pass

            self.result_queue.put(
                {
                    "frame":          rgb_frame,
                    "landmarks":      landmarks,
                    "active_gesture": stable_gesture,
                    "active_key":     stable_key,
                    "distance":       distance,
                    "confidence":     confidence,
                }
            )

            # Small yield to prevent pinning a CPU core at 100 %.
            time.sleep(0.01)

        if camera:
            camera.release()


# ============================================================================
#  Main GUI application
# ============================================================================

class GestureControllerApp:
    """
    Tkinter-based desktop dashboard for the Gesture Game Controller.

    Layout
    ------
    Left  : Live webcam viewport + Start / Stop / Capture buttons
    Right : Gesture config form, saved-gestures table, live status panel
    """

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Gesture Game Controller")
        self.root.geometry("1160x680")
        self.root.resizable(True, True)

        # --- State -----------------------------------------------------------
        self.is_running   = True          # cleared in on_closing
        self.worker_thread: Optional[CVWorker] = None
        self.result_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=2)
        self.app_state: Dict[str, Any] = {
            "running":   False,
            "threshold": config.DEFAULT_THRESHOLD,
        }
        self.current_landmarks: List[Dict[str, Any]] = []

        # --- Core CV components ----------------------------------------------
        # HandTracker is already initialised; model was checked before Tk opens.
        self.tracker          = HandTracker(model_path=config.MODEL_PATH)
        self.gesture_manager  = GestureManager(gestures_file=config.GESTURES_FILE)
        self.gesture_detector = GestureDetector()
        self.keyboard_mapper  = KeyboardMapper()

        # --- Build UI --------------------------------------------------------
        self._setup_styles()
        self._create_widgets()
        self.populate_gesture_table()

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Start UI polling loop
        self.root.after(15, self._update_loop)

    # ================================================================ styles
    def _setup_styles(self) -> None:
        """Configure a premium dark-mode ttk theme."""
        s = ttk.Style()
        s.theme_use("clam")

        BG    = "#121214"
        CARD  = "#1e1e24"
        ACC   = "#4f46e5"
        ACC_H = "#4338ca"
        FG    = "#f3f4f6"

        self.root.configure(bg=BG)

        s.configure(".",             background=BG,   foreground=FG)
        s.configure("TFrame",        background=BG)
        s.configure("Card.TFrame",   background=CARD, relief="flat")

        s.configure("TLabel",        background=BG,   foreground=FG,      font=("Segoe UI", 10))
        s.configure("Card.TLabel",   background=CARD, foreground=FG,      font=("Segoe UI", 10))
        s.configure("Title.TLabel",  background=BG,   foreground="#ffffff", font=("Segoe UI", 18, "bold"))
        s.configure("Header.TLabel", background=CARD, foreground="#ffffff", font=("Segoe UI", 12, "bold"))
        s.configure("Dim.TLabel",    background=CARD, foreground="#6b7280", font=("Segoe UI", 9))

        s.configure("TEntry",     fieldbackground="#2d2d34", foreground=FG)
        s.configure("TCombobox",  fieldbackground="#2d2d34", background="#2d2d34", foreground=FG)

        s.configure("TButton",         background=ACC,      foreground="#fff", font=("Segoe UI", 10, "bold"), borderwidth=0)
        s.map("TButton",               background=[("active", ACC_H)])
        s.configure("Success.TButton", background="#10b981", foreground="#fff", font=("Segoe UI", 10, "bold"), borderwidth=0)
        s.map("Success.TButton",       background=[("active", "#059669")])
        s.configure("Danger.TButton",  background="#ef4444", foreground="#fff", font=("Segoe UI", 10, "bold"), borderwidth=0)
        s.map("Danger.TButton",        background=[("active", "#dc2626")])

        s.configure("Treeview",
                    background=CARD, fieldbackground=CARD,
                    foreground=FG, rowheight=26, borderwidth=0)
        s.configure("Treeview.Heading",
                    background="#121214", foreground=FG,
                    font=("Segoe UI", 10, "bold"))
        s.map("Treeview", background=[("selected", ACC)])

    # =============================================================== widgets
    def _create_widgets(self) -> None:
        """Build the full widget hierarchy."""

        # Title banner
        title_row = ttk.Frame(self.root)
        title_row.pack(fill="x", padx=20, pady=(12, 6))
        ttk.Label(title_row, text="Gesture Game Controller", style="Title.TLabel").pack(side="left")

        # Main two-column pane
        pane = ttk.Frame(self.root)
        pane.pack(fill="both", expand=True, padx=20, pady=(0, 12))

        # ---- LEFT: camera + controls ----------------------------------------
        left = ttk.Frame(pane)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self.video_card = ttk.Frame(left, style="Card.TFrame", width=640, height=480)
        self.video_card.pack(fill="both", expand=True)
        self.video_card.pack_propagate(False)

        self.video_label = ttk.Label(
            self.video_card, text="Webcam Stopped",
            background="#000000", anchor="center",
        )
        self.video_label.pack(fill="both", expand=True, padx=10, pady=10)

        cam_ctrls = ttk.Frame(left)
        cam_ctrls.pack(fill="x", pady=8)

        self.btn_start = ttk.Button(
            cam_ctrls, text="▶  Start Video",
            command=self.start_webcam, style="Success.TButton",
        )
        self.btn_start.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.btn_stop = ttk.Button(
            cam_ctrls, text="■  Stop Video",
            command=self.stop_webcam, style="Danger.TButton", state="disabled",
        )
        self.btn_stop.pack(side="left", fill="x", expand=True, padx=4)

        self.btn_capture = ttk.Button(
            cam_ctrls, text="📷  Capture Hand Shape",
            command=self.capture_gesture, state="disabled",
        )
        self.btn_capture.pack(side="left", fill="x", expand=True, padx=(4, 0))

        # ---- RIGHT: config + table + status ---------------------------------
        right = ttk.Frame(pane)
        right.pack(side="right", fill="both", padx=(10, 0))

        # --- Gesture config card ---
        cfg_card = ttk.Frame(right, style="Card.TFrame")
        cfg_card.pack(fill="x", pady=(0, 8), ipady=8, ipadx=10)

        ttk.Label(cfg_card, text="Gesture Configuration", style="Header.TLabel").pack(
            anchor="w", padx=10, pady=(8, 4)
        )

        # Name field
        row = ttk.Frame(cfg_card, style="Card.TFrame")
        row.pack(fill="x", padx=10, pady=4)
        ttk.Label(row, text="Gesture Name:", style="Card.TLabel", width=14, anchor="w").pack(side="left")
        self.gesture_name_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.gesture_name_var, font=("Segoe UI", 10)).pack(
            side="left", fill="x", expand=True
        )

        # Key selector — readonly to prevent unresolvable key names
        row = ttk.Frame(cfg_card, style="Card.TFrame")
        row.pack(fill="x", padx=10, pady=4)
        ttk.Label(row, text="Mapped Key:", style="Card.TLabel", width=14, anchor="w").pack(side="left")
        self.mapped_key_var = tk.StringVar()
        self.key_combo = ttk.Combobox(
            row, textvariable=self.mapped_key_var,
            font=("Segoe UI", 10), state="readonly",
        )
        self.key_combo["values"] = (
            "w", "a", "s", "d",
            "space", "enter",
            "up", "down", "left", "right",
            "shift", "ctrl", "alt", "esc", "tab",
            "f1", "f2", "f3", "f4", "f5", "f6",
            "f7", "f8", "f9", "f10", "f11", "f12",
        )
        self.key_combo.current(0)
        self.key_combo.pack(side="left", fill="x", expand=True)

        # Threshold slider
        row = ttk.Frame(cfg_card, style="Card.TFrame")
        row.pack(fill="x", padx=10, pady=(10, 2))
        ttk.Label(row, text="Match Sensitivity:", style="Card.TLabel").pack(side="left")
        self.threshold_var = tk.DoubleVar(value=config.DEFAULT_THRESHOLD)
        self.lbl_thr = ttk.Label(
            row, text=f"{config.DEFAULT_THRESHOLD:.2f}",
            style="Card.TLabel", font=("Segoe UI", 10, "bold"),
        )
        self.lbl_thr.pack(side="right")

        slider_row = ttk.Frame(cfg_card, style="Card.TFrame")
        slider_row.pack(fill="x", padx=10, pady=(0, 6))
        ttk.Scale(
            slider_row, from_=0.05, to=0.40,
            variable=self.threshold_var,
            command=self._on_threshold_changed,
            orient="horizontal",
        ).pack(fill="x", expand=True)

        # --- Saved gestures table ---
        tbl_card = ttk.Frame(right, style="Card.TFrame")
        tbl_card.pack(fill="both", expand=True, pady=(0, 8), ipady=8, ipadx=10)

        ttk.Label(tbl_card, text="Saved Gestures", style="Header.TLabel").pack(
            anchor="w", padx=10, pady=(8, 4)
        )

        tree_frame = ttk.Frame(tbl_card, style="Card.TFrame")
        tree_frame.pack(fill="both", expand=True, padx=10)

        self.gesture_tree = ttk.Treeview(
            tree_frame, columns=("name", "key"), show="headings", height=7,
        )
        self.gesture_tree.heading("name", text="Gesture Name")
        self.gesture_tree.heading("key",  text="Mapped Key")
        self.gesture_tree.column("name", anchor="center", width=150)
        self.gesture_tree.column("key",  anchor="center", width=110)
        self.gesture_tree.pack(side="left", fill="both", expand=True)

        # Scrollbar for the table
        sb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.gesture_tree.yview)
        sb.pack(side="right", fill="y")
        self.gesture_tree.configure(yscrollcommand=sb.set)

        ttk.Button(
            tbl_card, text="Delete Selected", command=self.delete_gesture,
            style="Danger.TButton",
        ).pack(fill="x", padx=10, pady=6)

        # --- Live status card ---
        stat_card = ttk.Frame(right, style="Card.TFrame")
        stat_card.pack(fill="x", ipady=6, ipadx=10)

        ttk.Label(stat_card, text="Live Status", style="Header.TLabel").pack(
            anchor="w", padx=10, pady=(8, 4)
        )

        def _stat_row(label_text: str):
            r = ttk.Frame(stat_card, style="Card.TFrame")
            r.pack(fill="x", padx=10, pady=2)
            ttk.Label(r, text=label_text, style="Card.TLabel").pack(side="left")
            val = ttk.Label(r, text="—", style="Card.TLabel",
                            font=("Segoe UI", 10, "bold"), foreground="#6b7280")
            val.pack(side="right")
            return val

        self.lbl_gesture    = _stat_row("Matched Gesture:")
        self.lbl_distance   = _stat_row("Distance:")
        self.lbl_confidence = _stat_row("MP Confidence:")

    # ====================================================== threshold handler
    def _on_threshold_changed(self, val: str) -> None:
        v = float(val)
        self.lbl_thr.config(text=f"{v:.2f}")
        self.app_state["threshold"] = v

    # ============================================================== webcam
    def start_webcam(self) -> None:
        """Launch the CVWorker thread."""
        if self.app_state["running"]:
            return

        self.app_state["running"]   = True
        self.app_state["threshold"] = self.threshold_var.get()

        # Flush stale queue entries
        while not self.result_queue.empty():
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                break

        self.worker_thread = CVWorker(
            tracker          = self.tracker,
            gesture_manager  = self.gesture_manager,
            gesture_detector = self.gesture_detector,
            result_queue     = self.result_queue,
            app_state        = self.app_state,
        )
        self.worker_thread.start()

        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.btn_capture.config(state="normal")

    def stop_webcam(self) -> None:
        """Signal the worker to stop and reset the UI."""
        if not self.app_state["running"]:
            return

        self.app_state["running"] = False

        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.btn_capture.config(state="disabled")
        self.video_label.config(text="Webcam Stopped", image="")
        self.video_label.image = None

        self.keyboard_mapper.release_all()
        self.current_landmarks = []

        self.lbl_gesture.config(text="—",  foreground="#6b7280")
        self.lbl_distance.config(text="—", foreground="#6b7280")
        self.lbl_confidence.config(text="—", foreground="#6b7280")

    # ============================================================= gesture IO
    def capture_gesture(self) -> None:
        """Save current landmark snapshot as a named gesture template."""
        name = self.gesture_name_var.get().strip()
        key  = self.mapped_key_var.get().strip().lower()

        if not name:
            messagebox.showwarning("Input Required", "Please enter a gesture name.")
            return
        if not key:
            messagebox.showwarning("Input Required", "Please select a mapped key.")
            return
        if not self.current_landmarks:
            messagebox.showwarning(
                "Capture Failed",
                "No hand detected. Position your hand in the video stream and try again.",
            )
            return

        if self.gesture_manager.add_gesture(name, key, self.current_landmarks):
            messagebox.showinfo("Saved", f"'{name}' → '{key}' saved successfully.")
            self.gesture_name_var.set("")
            self.populate_gesture_table()
        else:
            messagebox.showerror("Error", "Failed to save gesture — hand pose may be invalid.")

    def delete_gesture(self) -> None:
        """Delete the Treeview-selected gesture."""
        sel = self.gesture_tree.selection()
        if not sel:
            messagebox.showwarning("No Selection", "Please select a gesture to delete.")
            return

        name = self.gesture_tree.item(sel, "values")[0]
        if messagebox.askyesno("Delete", f"Delete gesture '{name}'?"):
            if self.gesture_manager.delete_gesture(name):
                self.populate_gesture_table()
            else:
                messagebox.showerror("Error", "Failed to delete gesture.")

    def populate_gesture_table(self) -> None:
        """Reload the Treeview from GestureManager."""
        for item in self.gesture_tree.get_children():
            self.gesture_tree.delete(item)
        for g in self.gesture_manager.gestures:
            self.gesture_tree.insert("", "end", values=(g["name"], g["key"]))

    # ============================================================= update loop
    def _update_loop(self) -> None:
        """
        Poll the result queue and update the UI.
        Runs in the Tkinter main thread every ~15 ms.
        """
        if not self.is_running:
            return

        latest: Optional[Dict[str, Any]] = None

        # Drain queue — only process the newest result this tick
        while True:
            try:
                latest = self.result_queue.get_nowait()
            except queue.Empty:
                break

        if latest:
            if "error" in latest:
                self.stop_webcam()
                messagebox.showerror("Camera Error", latest["error"])
            else:
                self._process_result(latest)

        self.root.after(15, self._update_loop)

    def _process_result(self, result: Dict[str, Any]) -> None:
        """Apply one worker result: update video canvas, status labels, and keys."""
        rgb_frame      = result["frame"]        # Already RGB from worker
        self.current_landmarks = result["landmarks"]
        active_gesture = result["active_gesture"]
        active_key     = result["active_key"]
        distance       = result["distance"]
        confidence     = result["confidence"]

        # --- Key simulation --------------------------------------------------
        self.keyboard_mapper.update_keys(active_key if active_gesture else None)

        # --- Status labels ---------------------------------------------------
        if active_gesture:
            self.lbl_gesture.config(
                text=f"{active_gesture}  (↩ {active_key.upper() if active_key else '?'})",
                foreground="#10b981",
            )
            self.lbl_distance.config(text=f"{distance:.4f}", foreground="#10b981")
        else:
            self.lbl_gesture.config(text="None", foreground="#6b7280")
            dist_text = "N/A" if distance == float("inf") else f"{distance:.4f}"
            self.lbl_distance.config(
                text=dist_text,
                foreground="#6b7280" if distance == float("inf") else "#ef4444",
            )

        conf_color = "#10b981" if confidence >= config.MIN_DETECTION_CONFIDENCE else "#f59e0b"
        self.lbl_confidence.config(text=f"{confidence:.2f}", foreground=conf_color)

        # --- Video canvas ----------------------------------------------------
        pil_img = Image.fromarray(rgb_frame)

        w = self.video_card.winfo_width()
        h = self.video_card.winfo_height()
        if w < 100 or h < 100:
            w, h = 640, 480

        display_w = max(w - 20, 100)
        display_h = max(h - 20, 100)

        # Preserve camera aspect ratio
        orig_h, orig_w = rgb_frame.shape[:2]
        aspect = orig_w / orig_h
        if display_w / display_h > aspect:
            new_h, new_w = display_h, int(display_h * aspect)
        else:
            new_w, new_h = display_w, int(display_w / aspect)

        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(image=pil_img)
        self.video_label.config(image=photo, text="")
        self.video_label.image = photo  # prevent GC

    # ============================================================ teardown
    def on_closing(self) -> None:
        """Safely shut down all threads and release OS resources."""
        self.is_running           = False
        self.app_state["running"] = False
        self.keyboard_mapper.release_all()
        self.root.destroy()
