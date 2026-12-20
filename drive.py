"""Run a steering checkpoint and record a local simulator trial."""
import argparse
import base64
import csv
import hashlib
import os
import time
from contextlib import redirect_stdout
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TRIALS = Path(__file__).resolve().parent / "trials"
VIDEO_FPS = 6
PHOTO_INTERVAL = 0.8


class TrialRecorder:
    """Keep the raw camera frames and the commands on the same clock."""

    def __init__(self, folder, model_path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "model_path.txt").write_text(str(model_path), encoding="utf-8")
        # The root model.h5 changes after training. The hash identifies this trial's weights.
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        (folder / "model_sha256.txt").write_text(digest, encoding="utf-8")
        self.log = (folder / "telemetry.csv").open("w", newline="", buffering=1)
        self.writer = csv.writer(self.log)
        self.writer.writerow(["frame", "seconds", "speed", "steering", "throttle", "view"])
        self.frame = 0
        self.start = None
        self.next_photo = 0.0
        self.next_video = 0.0
        self.video = None

    def record(self, now, raw, rgb, speed, steering, throttle):
        if self.start is None:
            self.start = now
        seconds = now - self.start
        name = ""
        if seconds >= self.next_photo:
            name = f"view_{self.frame:06d}.jpg"
            (self.folder / name).write_bytes(raw)
            self.next_photo = seconds + PHOTO_INTERVAL

        if seconds >= self.next_video:
            if self.video is None:
                height, width = rgb.shape[:2]
                self.video = cv2.VideoWriter(
                    str(self.folder / "run.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                    VIDEO_FPS, (width, height),
                )
                if not self.video.isOpened():
                    print("Video unavailable. Recording telemetry and snapshots only.", flush=True)
            if self.video.isOpened():
                self.video.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            self.next_video = (int(seconds * VIDEO_FPS) + 1) / VIDEO_FPS

        self.writer.writerow([self.frame, round(seconds, 3), speed, round(steering, 6), round(throttle, 6), name])
        self.frame += 1

    def close(self):
        if self.video is not None:
            self.video.release()
        self.log.close()


def serve(model, recorder, use_project):
    import eventlet
    import eventlet.wsgi
    import socketio
    import TestSimulation as project

    sio = project.sio
    project.model = model
    original_send = project.sendControl
    command = None

    def capture_command(steering, throttle):
        nonlocal command
        command = (float(steering), float(throttle))
        original_send(steering, throttle)

    @sio.on("telemetry")
    def drive(sid, data):
        if not data:
            return
        now = time.monotonic()
        raw = base64.b64decode(data["image"])
        with Image.open(BytesIO(raw)) as image:
            rgb = np.asarray(image.convert("RGB"))
        speed = float(data["speed"])

        if use_project:
            with redirect_stdout(quiet):
                project.telemetry(sid, data)
            steering, throttle = command
        else:
            image = project.preProcessing(rgb).astype(np.float32)
            steering = float(model(image[None], training=False).numpy().item())
            throttle = 1.0 - speed / project.maxSpeed
            sio.emit("steer", {"steering_angle": str(steering), "throttle": str(throttle)}, room=sid)
        recorder.record(now, raw, rgb, speed, steering, throttle)

    if use_project:
        project.sendControl = capture_command
    with open(os.devnull, "w") as quiet:
        listener = eventlet.listen(("127.0.0.1", 4567))
        print(f"Ready on localhost:4567 | Recording to {recorder.folder}", flush=True)
        server = eventlet.spawn(eventlet.wsgi.server, listener, socketio.Middleware(sio), log_output=False)
        while not server.dead:
            if (recorder.folder / "finish").exists():
                return
            eventlet.sleep(0.5)
        server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to a single-camera Keras model")
    parser.add_argument("trial", help="New folder name under trials/")
    parser.add_argument("--project-controller", action="store_true", help="Use TestSimulation.py for each command")
    args = parser.parse_args()
    if not args.trial or Path(args.trial).name != args.trial or args.trial in {".", ".."}:
        parser.error("Choose a single trial folder name.")
    folder = TRIALS / args.trial
    if folder.exists():
        parser.error(f"Trial already exists: {folder}")
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    from tensorflow.keras.models import load_model

    model_path = args.model.resolve()
    model = load_model(str(model_path), compile=False)
    model(np.zeros((1, 66, 200, 3), dtype=np.float32), training=False)
    recorder = TrialRecorder(folder, model_path)
    try:
        serve(model, recorder, args.project_controller)
    except KeyboardInterrupt:
        print("Recording stopped.")
    finally:
        recorder.close()


if __name__ == "__main__":
    main()
