from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


DISPLAY_MAX_W = 1400
DISPLAY_MAX_H = 1000
WINDOW_NAME = "Pick Treadmill Origin"


def read_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {frame_idx} from {video_path}")
    return frame


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for {path}")
    path.write_bytes(encoded.tobytes())


def fit_scale(width: int, height: int, max_w: int, max_h: int) -> float:
    if width <= 0 or height <= 0:
        return 1.0
    return min(max_w / width, max_h / height, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick treadmill 3D origin point from a single video frame.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--view", required=True, choices=["front", "side"])
    parser.add_argument("--frame-idx", type=int, default=0)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-image", default="")
    args = parser.parse_args()

    video_path = Path(args.video)
    output_json = Path(args.output_json)
    output_image = Path(args.output_image) if args.output_image else output_json.with_suffix(".png")
    output_json.parent.mkdir(parents=True, exist_ok=True)

    frame = read_frame(video_path, args.frame_idx)
    save_image(output_image, frame)
    frame_h, frame_w = frame.shape[:2]
    display_scale = fit_scale(frame_w, frame_h, DISPLAY_MAX_W, DISPLAY_MAX_H)
    display_w = max(1, int(round(frame_w * display_scale)))
    display_h = max(1, int(round(frame_h * display_scale)))

    selected = {"x": None, "y": None}

    def redraw() -> np.ndarray:
        canvas = frame.copy()
        if args.view == "side":
            title = "Side origin: +X is right, +Z is up"
        else:
            title = "Front origin: +Y is left"
        cv2.putText(canvas, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Left click: select origin | Enter: save | q: quit", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        if selected["x"] is not None and selected["y"] is not None:
            center = (int(selected["x"]), int(selected["y"]))
            cv2.drawMarker(canvas, center, (0, 255, 0), cv2.MARKER_CROSS, 30, 2)
            cv2.circle(canvas, center, 8, (0, 255, 0), 2)
            cv2.putText(canvas, f"origin=({center[0]}, {center[1]})", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        if display_scale != 1.0:
            canvas = cv2.resize(canvas, (display_w, display_h), interpolation=cv2.INTER_LINEAR)
        return canvas

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            mapped_x = int(round(x / display_scale))
            mapped_y = int(round(y / display_scale))
            selected["x"] = int(np.clip(mapped_x, 0, frame_w - 1))
            selected["y"] = int(np.clip(mapped_y, 0, frame_h - 1))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, display_w, display_h)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    while True:
        cv2.imshow(WINDOW_NAME, redraw())
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10):
            if selected["x"] is None or selected["y"] is None:
                continue
            break
        if key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit("Cancelled")

    cv2.destroyAllWindows()

    payload = {
        "video": str(video_path),
        "view": args.view,
        "frame_idx": int(args.frame_idx),
        "origin_x": int(selected["x"]),
        "origin_y": int(selected["y"]),
        "image": str(output_image),
        "frame_width": int(frame_w),
        "frame_height": int(frame_h),
        "display_scale": float(display_scale),
        "axis_convention": {
            "side": {"positive_x": "right", "positive_z": "up"},
            "front": {"positive_y": "left"},
        },
    }
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output_json)
    print(output_image)


if __name__ == "__main__":
    main()
