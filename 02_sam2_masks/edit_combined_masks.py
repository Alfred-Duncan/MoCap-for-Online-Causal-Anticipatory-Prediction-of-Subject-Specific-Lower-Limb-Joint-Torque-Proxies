import argparse
import os
import shutil
from dataclasses import dataclass

import cv2
import numpy as np


DISPLAY_MAX_WIDTH = 900
DISPLAY_MAX_HEIGHT = 1400
LAYER_KEYS = ["upper_leg", "lower_leg", "shoe"]


@dataclass
class FrameState:
    frame_idx: int
    layer_path: str
    combined_path: str
    original_layer: np.ndarray
    working_layer: np.ndarray


def safe_imread(path: str, flags: int) -> np.ndarray | None:
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def safe_imwrite(path: str, image: np.ndarray) -> None:
    ext = os.path.splitext(path)[1] or ".png"
    ok, buffer = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"could not encode image for {path}")
    buffer.tofile(path)


def compute_display_scale(mask_shape: tuple[int, int]) -> float:
    h, w = mask_shape
    return min(DISPLAY_MAX_WIDTH / w, DISPLAY_MAX_HEIGHT / h, 1.0)


def resize_mask(mask: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return mask
    h, w = mask.shape[:2]
    return cv2.resize(mask, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_NEAREST)


def resolve_masks_dir(result_dir: str) -> str:
    if os.path.isdir(os.path.join(result_dir, "masks")):
        return os.path.join(result_dir, "masks")
    if os.path.basename(result_dir).lower() == "masks":
        return result_dir
    raise FileNotFoundError(f"could not find masks under: {result_dir}")


def load_frame_states(masks_dir: str, layer: str, start_frame: int, end_frame: int) -> list[FrameState]:
    states: list[FrameState] = []
    layer_dir = os.path.join(masks_dir, layer)
    combined_dir = os.path.join(masks_dir, "combined")
    for frame_idx in range(start_frame, end_frame + 1):
        layer_path = os.path.join(layer_dir, f"{frame_idx:06d}.png")
        combined_path = os.path.join(combined_dir, f"{frame_idx:06d}.png")
        mask = safe_imread(layer_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(layer_path)
        mask_bin = (mask > 127).astype(np.uint8) * 255
        states.append(
            FrameState(
                frame_idx=frame_idx,
                layer_path=layer_path,
                combined_path=combined_path,
                original_layer=mask_bin.copy(),
                working_layer=mask_bin.copy(),
            )
        )
    return states


def ensure_backup(mask_path: str, backup_root: str) -> None:
    os.makedirs(backup_root, exist_ok=True)
    backup_path = os.path.join(backup_root, os.path.basename(mask_path))
    if not os.path.exists(backup_path):
        shutil.copy2(mask_path, backup_path)


def load_layer_mask(path: str, fallback_shape: tuple[int, int]) -> np.ndarray:
    mask = safe_imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros(fallback_shape, dtype=np.uint8)
    return (mask > 127).astype(np.uint8) * 255


def recompute_combined(masks_dir: str, frame_idx: int, shape: tuple[int, int]) -> np.ndarray:
    combined = np.zeros(shape, dtype=np.uint8)
    for layer_key in LAYER_KEYS:
        layer_path = os.path.join(masks_dir, layer_key, f"{frame_idx:06d}.png")
        layer_mask = load_layer_mask(layer_path, shape)
        combined = np.maximum(combined, layer_mask)
    return combined


def draw_ui(mask: np.ndarray, layer: str, frame_idx: int, brush_radius: int, erase: bool, dirty: bool) -> np.ndarray:
    vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    header = f"{layer} | frame {frame_idx} | {'ERASE' if erase else 'DRAW'} | brush {brush_radius}px | {'modified' if dirty else 'saved'}"
    footer = "LMB paint | e toggle erase | [ ] size | r reset | s save | n/p next-prev | q quit"
    cv2.putText(vis, header, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(vis, footer, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 255, 180), 2)
    return vis


def edit_masks(states: list[FrameState], masks_dir: str, layer: str, backup_root: str) -> None:
    if not states:
        return

    window_name = f"{layer} Mask Editor"
    flags = cv2.WINDOW_NORMAL
    if hasattr(cv2, "WINDOW_KEEPRATIO"):
        flags |= cv2.WINDOW_KEEPRATIO
    cv2.namedWindow(window_name, flags)

    current_idx = 0
    brush_radius = 16
    erase = False
    dirty: dict[int, bool] = {i: False for i in range(len(states))}
    scale = compute_display_scale(states[0].working_layer.shape)
    cv2.resizeWindow(
        window_name,
        int(round(states[0].working_layer.shape[1] * scale)),
        int(round(states[0].working_layer.shape[0] * scale)),
    )

    drawing = {"active": False}

    def set_callback() -> None:
        state = states[current_idx]

        def _callback(event, x, y, flags, param):
            px = int(np.clip(round(x / scale), 0, state.working_layer.shape[1] - 1))
            py = int(np.clip(round(y / scale), 0, state.working_layer.shape[0] - 1))
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing["active"] = True
            elif event == cv2.EVENT_LBUTTONUP:
                drawing["active"] = False
            elif event == cv2.EVENT_MOUSEMOVE and not drawing["active"]:
                return
            if drawing["active"] or event == cv2.EVENT_LBUTTONDOWN:
                value = 0 if erase else 255
                radius = max(1, int(round(brush_radius / max(scale, 1e-6))))
                cv2.circle(state.working_layer, (px, py), radius, value, -1)
                dirty[current_idx] = True

        cv2.setMouseCallback(window_name, _callback)

    def save_current() -> None:
        state = states[current_idx]
        ensure_backup(state.layer_path, backup_root)
        ensure_backup(state.combined_path, os.path.join(os.path.dirname(backup_root), "combined_manual_backup"))
        safe_imwrite(state.layer_path, state.working_layer)
        combined = recompute_combined(masks_dir, state.frame_idx, state.working_layer.shape)
        safe_imwrite(state.combined_path, combined)
        dirty[current_idx] = False

    set_callback()
    while True:
        state = states[current_idx]
        vis = draw_ui(state.working_layer, layer, state.frame_idx, brush_radius, erase, dirty[current_idx])
        cv2.imshow(window_name, resize_mask(vis, scale))
        key = cv2.waitKey(16) & 0xFF

        if key == ord("q"):
            break
        if key == ord("e"):
            erase = not erase
        elif key == ord("["):
            brush_radius = max(2, brush_radius - 4)
        elif key == ord("]"):
            brush_radius += 4
        elif key == ord("r"):
            state.working_layer = state.original_layer.copy()
            dirty[current_idx] = True
            set_callback()
        elif key == ord("s"):
            save_current()
        elif key == ord("n"):
            if dirty[current_idx]:
                save_current()
            if current_idx < len(states) - 1:
                current_idx += 1
                set_callback()
        elif key == ord("p"):
            if dirty[current_idx]:
                save_current()
            if current_idx > 0:
                current_idx -= 1
                set_callback()
        elif key in (13, 10):
            if dirty[current_idx]:
                save_current()
            if current_idx < len(states) - 1:
                current_idx += 1
                set_callback()

    cv2.destroyWindow(window_name)


def parse_args():
    parser = argparse.ArgumentParser(description="Manually paint a mask layer and refresh combined masks for a selected frame range.")
    parser.add_argument("--result-dir", required=True, help="merged result directory or masks directory")
    parser.add_argument("--layer", default="lower_leg", choices=LAYER_KEYS, help="mask layer to edit")
    parser.add_argument("--start-frame", type=int, required=True, help="inclusive start frame")
    parser.add_argument("--end-frame", type=int, required=True, help="inclusive end frame")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.end_frame < args.start_frame:
        raise ValueError("end-frame must be >= start-frame")

    masks_dir = resolve_masks_dir(args.result_dir)
    states = load_frame_states(masks_dir, args.layer, args.start_frame, args.end_frame)
    backup_root = os.path.join(masks_dir, f"{args.layer}_manual_backup")
    edit_masks(states, masks_dir, args.layer, backup_root)
    print(f"edited layer: {os.path.join(masks_dir, args.layer)}")
    print(f"updated combined: {os.path.join(masks_dir, 'combined')}")
    print(f"backup dir: {backup_root}")
    print(f"range: {args.start_frame} -> {args.end_frame}")


if __name__ == "__main__":
    main()
