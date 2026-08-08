import argparse
import gc
import json
import os
import shutil
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch


OUTPUT_ROOT = "tracking_results_sam2"
DISPLAY_MAX_WIDTH = 900
DISPLAY_MAX_HEIGHT = 1400


@dataclass
class PromptObject:
    key: str
    label: str
    color: tuple[int, int, int]
    obj_id: int


PROMPT_OBJECTS = [
    PromptObject("upper_leg", "Upper Leg", (0, 255, 0), 1),
    PromptObject("lower_leg", "Lower Leg", (0, 200, 255), 2),
    PromptObject("shoe", "Shoe", (255, 0, 255), 3),
]


def safe_imwrite(path: str, image: np.ndarray) -> None:
    ext = os.path.splitext(path)[1] or ".png"
    ok, buffer = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"could not encode image for {path}")
    buffer.tofile(path)


def safe_imread(path: str) -> np.ndarray | None:
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def ensure_sam2_imports():
    try:
        from sam2.build_sam import build_sam2_video_predictor  # type: ignore
        from sam2.sam2_video_predictor import SAM2VideoPredictor  # type: ignore
        return build_sam2_video_predictor, SAM2VideoPredictor
    except Exception as exc:
        raise RuntimeError(
            "SAM2 is not installed in this Python environment. "
            "Install the official package/repo first, then rerun this script."
        ) from exc


def compute_display_scale(frame_shape: tuple[int, int, int]) -> float:
    h, w = frame_shape[:2]
    return min(DISPLAY_MAX_WIDTH / w, DISPLAY_MAX_HEIGHT / h, 1.0)


def resize_frame(frame: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return frame
    h, w = frame.shape[:2]
    return cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def get_video_orientation_degrees(cap: cv2.VideoCapture) -> int:
    prop = getattr(cv2, "CAP_PROP_ORIENTATION_META", None)
    if prop is None:
        return 0
    try:
        value = int(round(cap.get(prop)))
    except Exception:
        return 0
    return value if value in (0, 90, 180, 270) else 0


def apply_orientation(frame: np.ndarray, orientation_degrees: int) -> np.ndarray:
    if orientation_degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if orientation_degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if orientation_degrees == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def normalize_path_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def load_json_if_exists(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def extract_video_path_from_result_dir(result_dir: str) -> str | None:
    candidate_files = [
        "sam2_prompts.json",
        "sam2_range_prompts.json",
        "sam2_marker_prompts.json",
        "range_info.json",
    ]
    for file_name in candidate_files:
        data = load_json_if_exists(os.path.join(result_dir, file_name))
        if not data:
            continue
        meta = data.get("_meta", data)
        video_path = meta.get("video_path")
        if video_path:
            return str(video_path)
    return None


def index_jpg_frames(frames_dir: str) -> dict[int, str]:
    indexed: dict[int, str] = {}
    if not os.path.isdir(frames_dir):
        return indexed
    for path in sorted(Path(frames_dir).glob("*.jpg")):
        try:
            indexed[int(path.stem)] = str(path)
        except ValueError:
            continue
    return indexed


def copy_indexed_frames(indexed: dict[int, str], required_indices: list[int], dst_dir: str) -> list[str]:
    os.makedirs(dst_dir, exist_ok=True)
    copied_paths: list[str] = []
    for idx in required_indices:
        src = indexed[idx]
        dst = os.path.join(dst_dir, f"{idx:06d}.jpg")
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        copied_paths.append(dst)
    return copied_paths


def find_reusable_frames(
    video_path: str,
    required_indices: list[int],
    search_roots: list[str],
    frame_dir_names: tuple[str, ...] = ("oriented_frames", "oriented_range_frames"),
) -> tuple[list[str], str] | None:
    wanted_video = normalize_path_key(video_path)
    candidates: list[tuple[float, str]] = []
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for entry in os.scandir(root):
            if entry.is_dir():
                candidates.append((entry.stat().st_mtime, entry.path))
    candidates.sort(reverse=True)

    for _, result_dir in candidates:
        source_video = extract_video_path_from_result_dir(result_dir)
        if not source_video or normalize_path_key(source_video) != wanted_video:
            continue
        for frame_dir_name in frame_dir_names:
            frames_dir = os.path.join(result_dir, frame_dir_name)
            indexed = index_jpg_frames(frames_dir)
            if not indexed:
                continue
            if all(idx in indexed for idx in required_indices):
                return [indexed[idx] for idx in required_indices], frames_dir
    return None


def get_video_basic_info(video_path: str) -> tuple[float, tuple[int, int], int, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    orientation = get_video_orientation_degrees(cap)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"could not read first frame from video: {video_path}")
    frame = apply_orientation(frame, orientation)
    frame_size = (frame.shape[1], frame.shape[0])
    return fps, frame_size, orientation, total_frames


def extract_frames(video_path: str, temp_dir: str, max_frames: int | None = None) -> tuple[list[str], float, tuple[int, int], int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    orientation = get_video_orientation_degrees(cap)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_paths: list[str] = []
    frame_size = None
    frame_idx = 0
    while cap.isOpened():
        if max_frames is not None and frame_idx >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        frame = apply_orientation(frame, orientation)
        if frame_size is None:
            frame_size = (frame.shape[1], frame.shape[0])
        frame_path = os.path.join(temp_dir, f"{frame_idx:06d}.jpg")
        safe_imwrite(frame_path, frame)
        frame_paths.append(frame_path)
        frame_idx += 1
    cap.release()
    if not frame_paths or frame_size is None:
        raise RuntimeError("no frames extracted from video")
    return frame_paths, fps, frame_size, orientation


def prepare_full_video_frames(
    video_path: str,
    frames_dir: str,
    max_frames: int | None,
    search_roots: list[str],
) -> tuple[list[str], float, tuple[int, int], int, str | None]:
    fps, frame_size, orientation, total_frames = get_video_basic_info(video_path)
    required_count = total_frames if max_frames is None else min(total_frames, max_frames)
    required_indices = list(range(required_count))
    reusable = find_reusable_frames(video_path, required_indices, search_roots)
    if reusable is not None:
        _, reused_from = reusable
        indexed = index_jpg_frames(reused_from)
        frame_paths = copy_indexed_frames(indexed, required_indices, frames_dir)
        return frame_paths, fps, frame_size, orientation, reused_from
    frame_paths, fps, frame_size, orientation = extract_frames(video_path, frames_dir, max_frames=max_frames)
    return frame_paths, fps, frame_size, orientation, None


def draw_mask_overlays(frame: np.ndarray, prompt_masks: dict[str, np.ndarray]) -> np.ndarray:
    canvas = frame.copy()
    for obj in PROMPT_OBJECTS:
        mask = prompt_masks.get(obj.key)
        if mask is None:
            continue
        canvas[mask > 0] = (
            0.65 * canvas[mask > 0] + 0.35 * np.array(obj.color, dtype=np.float32)
        ).astype(np.uint8)
        ys, xs = np.where(mask > 0)
        if len(xs) > 0:
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            cv2.rectangle(canvas, (x1, y1), (x2, y2), obj.color, 2)
            cv2.putText(canvas, obj.label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, obj.color, 2)
    return canvas


def load_prompt_masks(prompts_json: str) -> dict[str, np.ndarray]:
    with open(prompts_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    masks_meta = data.get("prompt_masks", {})
    base_dir = os.path.dirname(prompts_json)
    prompt_masks: dict[str, np.ndarray] = {}
    for obj in PROMPT_OBJECTS:
        rel_path = masks_meta.get(obj.key)
        if not rel_path:
            continue
        mask = safe_imread(os.path.join(base_dir, rel_path))
        if mask is None:
            raise RuntimeError(f"could not load prompt mask for {obj.key} from {rel_path}")
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        prompt_masks[obj.key] = (mask > 127).astype(np.uint8) * 255
    return prompt_masks


def select_prompt_masks(first_frame: np.ndarray, prompts_json: str | None) -> dict[str, np.ndarray]:
    if prompts_json:
        return load_prompt_masks(prompts_json)

    scale = compute_display_scale(first_frame.shape)
    display_frame = resize_frame(first_frame, scale)
    window_name = "SAM2 Prompt Setup"
    flags = cv2.WINDOW_NORMAL
    if hasattr(cv2, "WINDOW_KEEPRATIO"):
        flags |= cv2.WINDOW_KEEPRATIO
    cv2.namedWindow(window_name, flags)
    cv2.resizeWindow(window_name, display_frame.shape[1], display_frame.shape[0])

    prompt_masks: dict[str, np.ndarray] = {}
    brush_radius = max(8, int(round(18 * scale)))
    drawing = {"active": False, "erase": False}

    def render(current_key: str | None, current_mask: np.ndarray | None) -> np.ndarray:
        merged_masks = {k: v.copy() for k, v in prompt_masks.items()}
        if current_key is not None and current_mask is not None:
            merged_masks[current_key] = current_mask
        full = draw_mask_overlays(first_frame, merged_masks)
        disp = resize_frame(full, scale)
        if current_key is not None:
            color = next(obj.color for obj in PROMPT_OBJECTS if obj.key == current_key)
            cv2.putText(
                disp,
                f"Paint {current_key} | brush {brush_radius}px | ENTER confirm | e erase | c clear | [ ] size | q quit",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )
        return disp

    def make_mouse_callback(mask: np.ndarray):
        def _callback(event, x, y, flags, param):
            nonlocal brush_radius
            px = int(np.clip(round(x / scale), 0, first_frame.shape[1] - 1))
            py = int(np.clip(round(y / scale), 0, first_frame.shape[0] - 1))
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing["active"] = True
            elif event == cv2.EVENT_LBUTTONUP:
                drawing["active"] = False
            elif event == cv2.EVENT_MOUSEMOVE and not drawing["active"]:
                return
            if drawing["active"] or event == cv2.EVENT_LBUTTONDOWN:
                value = 0 if drawing["erase"] else 255
                cv2.circle(mask, (px, py), max(1, int(round(brush_radius / max(scale, 1e-6)))), value, -1)
        return _callback

    for obj in PROMPT_OBJECTS:
        current_mask = np.zeros(first_frame.shape[:2], dtype=np.uint8)
        drawing["active"] = False
        drawing["erase"] = False
        cv2.setMouseCallback(window_name, make_mouse_callback(current_mask))
        while True:
            cv2.imshow(window_name, render(obj.key, current_mask))
            key = cv2.waitKey(16) & 0xFF
            if key == ord("q"):
                cv2.destroyWindow(window_name)
                raise RuntimeError("prompt setup cancelled")
            if key in (13, 10):
                if np.count_nonzero(current_mask) == 0:
                    continue
                prompt_masks[obj.key] = current_mask.copy()
                break
            if key == ord("e"):
                drawing["erase"] = not drawing["erase"]
            if key == ord("c"):
                current_mask.fill(0)
            if key == ord("["):
                brush_radius = max(2, brush_radius - 4)
            if key == ord("]"):
                brush_radius += 4
    cv2.destroyWindow(window_name)
    return prompt_masks


def save_prompts_json(path: str, prompt_masks: dict[str, np.ndarray], frame_size: tuple[int, int], orientation: int, video_path: str) -> None:
    mask_dir = os.path.splitext(path)[0] + "_prompt_masks"
    os.makedirs(mask_dir, exist_ok=True)
    mask_map = {}
    for obj in PROMPT_OBJECTS:
        mask = prompt_masks.get(obj.key)
        if mask is None:
            continue
        filename = f"{obj.key}.png"
        safe_imwrite(os.path.join(mask_dir, filename), mask)
        mask_map[obj.key] = os.path.join(os.path.basename(mask_dir), filename)
    payload = {
        "_meta": {
            "video_path": video_path,
            "frame_width": int(frame_size[0]),
            "frame_height": int(frame_size[1]),
            "orientation_meta": int(orientation),
        },
        "prompt_masks": mask_map,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def load_sam2_predictor(args):
    build_sam2_video_predictor, SAM2VideoPredictor = ensure_sam2_imports()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.checkpoint and args.config:
        predictor = build_sam2_video_predictor(
            args.config,
            args.checkpoint,
            device=device,
            apply_postprocessing=False,
        )
    else:
        predictor = SAM2VideoPredictor.from_pretrained(args.model_id)
        predictor = predictor.to(device)
    return predictor, device


def link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def make_chunk_frame_dir(frame_paths: list[str], start_idx: int, end_idx: int, parent_dir: str) -> str:
    chunk_dir = os.path.join(parent_dir, f"chunk_{start_idx:06d}_{end_idx - 1:06d}")
    os.makedirs(chunk_dir, exist_ok=True)
    for local_idx, src_path in enumerate(frame_paths[start_idx:end_idx]):
        dst_path = os.path.join(chunk_dir, f"{local_idx:06d}.jpg")
        if not os.path.exists(dst_path):
            link_or_copy(src_path, dst_path)
    return chunk_dir


def initialize_chunk_prompts(
    predictor,
    inference_state,
    prompt_masks: dict[str, np.ndarray],
    init_masks: dict[int, np.ndarray] | None,
) -> None:
    for obj in PROMPT_OBJECTS:
        mask = None
        if init_masks is not None:
            mask = init_masks.get(obj.obj_id)
        if mask is None:
            mask = prompt_masks.get(obj.key)
        if mask is None:
            continue
        predictor.add_new_mask(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=obj.obj_id,
            mask=(mask > 0).astype(np.uint8),
        )


def prepare_output_sinks(output_dir: str, frame_paths: list[str], fps: float):
    mask_root = os.path.join(output_dir, "masks")
    os.makedirs(mask_root, exist_ok=True)
    for obj in PROMPT_OBJECTS:
        os.makedirs(os.path.join(mask_root, obj.key), exist_ok=True)
    os.makedirs(os.path.join(mask_root, "combined"), exist_ok=True)
    first_frame = safe_imread(frame_paths[0])
    if first_frame is None:
        raise RuntimeError("could not read first extracted frame")
    h, w = first_frame.shape[:2]
    out_video = os.path.join(output_dir, "sam2_overlay.mp4")
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    return mask_root, writer, out_video, (w, h)


def write_frame_result(
    frame_idx: int,
    frame_path: str,
    masks: dict[int, np.ndarray],
    mask_root: str,
    writer: cv2.VideoWriter,
) -> None:
    obj_map = {obj.obj_id: obj for obj in PROMPT_OBJECTS}
    frame = safe_imread(frame_path)
    if frame is None:
        return
    h, w = frame.shape[:2]
    overlay = frame.copy()
    combined = np.zeros((h, w), dtype=np.uint8)
    for obj_id, mask in masks.items():
        obj = obj_map.get(obj_id)
        if obj is None:
            continue
        mask_u8 = (mask > 0).astype(np.uint8) * 255
        combined = np.maximum(combined, mask_u8)
        overlay[mask_u8 > 0] = (
            0.65 * overlay[mask_u8 > 0] + 0.35 * np.array(obj.color, dtype=np.float32)
        ).astype(np.uint8)
        safe_imwrite(os.path.join(mask_root, obj.key, f"{frame_idx:06d}.png"), mask_u8)
    safe_imwrite(os.path.join(mask_root, "combined", f"{frame_idx:06d}.png"), combined)
    cv2.putText(overlay, f"frame {frame_idx}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    writer.write(overlay)


def run_sam2_segmentation(
    predictor,
    device: str,
    frames_dir: str,
    prompt_masks: dict[str, np.ndarray],
    offload_video_to_cpu: bool,
    offload_state_to_cpu: bool,
    async_loading_frames: bool,
) -> dict[int, dict[int, np.ndarray]]:
    init_kwargs = {
        "video_path": frames_dir,
        "offload_video_to_cpu": offload_video_to_cpu,
        "offload_state_to_cpu": offload_state_to_cpu,
        "async_loading_frames": async_loading_frames,
    }
    try:
        inference_state = predictor.init_state(**init_kwargs)
    except TypeError:
        inference_state = predictor.init_state(frames_dir)

    autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()
    with torch.inference_mode(), autocast_ctx:
        if hasattr(predictor, "reset_state"):
            predictor.reset_state(inference_state)
        for obj in PROMPT_OBJECTS:
            mask = prompt_masks.get(obj.key)
            if mask is None:
                continue
            predictor.add_new_mask(
                inference_state=inference_state,
                frame_idx=0,
                obj_id=obj.obj_id,
                mask=(mask > 0).astype(np.uint8),
            )

        video_segments: dict[int, dict[int, np.ndarray]] = {}
        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
            frame_masks: dict[int, np.ndarray] = {}
            for i, out_obj_id in enumerate(out_obj_ids):
                mask = (out_mask_logits[i] > 0.0).detach().cpu().numpy()
                frame_masks[int(out_obj_id)] = np.squeeze(mask).astype(np.uint8)
            video_segments[int(out_frame_idx)] = frame_masks
    return video_segments


def run_sam2_segmentation_chunked(
    predictor,
    device: str,
    frame_paths: list[str],
    prompt_masks: dict[str, np.ndarray],
    working_dir: str,
    output_dir: str,
    fps: float,
    offload_video_to_cpu: bool,
    offload_state_to_cpu: bool,
    async_loading_frames: bool,
    chunk_size: int,
    overlap: int,
) -> str:
    mask_root, writer, out_video, _ = prepare_output_sinks(output_dir, frame_paths, fps)
    autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()

    total_frames = len(frame_paths)
    start_idx = 0
    next_init_masks: dict[int, np.ndarray] | None = None
    written_until = 0

    while start_idx < total_frames:
        end_idx = min(total_frames, start_idx + chunk_size)
        chunk_dir = make_chunk_frame_dir(frame_paths, start_idx, end_idx, working_dir)
        init_kwargs = {
            "video_path": chunk_dir,
            "offload_video_to_cpu": offload_video_to_cpu,
            "offload_state_to_cpu": offload_state_to_cpu,
            "async_loading_frames": async_loading_frames,
        }
        try:
            inference_state = predictor.init_state(**init_kwargs)
        except TypeError:
            inference_state = predictor.init_state(chunk_dir)

        with torch.inference_mode(), autocast_ctx:
            if hasattr(predictor, "reset_state"):
                predictor.reset_state(inference_state)
            initialize_chunk_prompts(predictor, inference_state, prompt_masks, next_init_masks)

            boundary_global_idx = None if end_idx >= total_frames else max(start_idx, end_idx - overlap)
            boundary_masks: dict[int, np.ndarray] = {}

            for local_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
                inference_state,
                start_frame_idx=0,
                max_frame_num_to_track=end_idx - start_idx,
            ):
                global_idx = start_idx + int(local_frame_idx)
                frame_masks: dict[int, np.ndarray] = {}
                for i, out_obj_id in enumerate(out_obj_ids):
                    mask = (out_mask_logits[i] > 0.0).detach().cpu().numpy()
                    frame_masks[int(out_obj_id)] = np.squeeze(mask).astype(np.uint8)
                if global_idx >= written_until:
                    write_frame_result(global_idx, frame_paths[global_idx], frame_masks, mask_root, writer)
                if boundary_global_idx is not None and global_idx == boundary_global_idx:
                    boundary_masks = {obj_id: mask.copy() for obj_id, mask in frame_masks.items()}

        if end_idx >= total_frames:
            written_until = total_frames
            next_init_masks = None
            start_idx = total_frames
        else:
            written_until = end_idx
            next_init_masks = boundary_masks if boundary_masks else None
            start_idx = max(start_idx + 1, end_idx - overlap)

        del inference_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(chunk_dir, ignore_errors=True)

    writer.release()
    return out_video


def save_masks_and_video(frame_paths: list[str], fps: float, output_dir: str, video_segments: dict[int, dict[int, np.ndarray]]) -> str:
    mask_root = os.path.join(output_dir, "masks")
    os.makedirs(mask_root, exist_ok=True)
    obj_map = {obj.obj_id: obj for obj in PROMPT_OBJECTS}

    first_frame = safe_imread(frame_paths[0])
    if first_frame is None:
        raise RuntimeError("could not read first extracted frame")
    h, w = first_frame.shape[:2]
    out_video = os.path.join(output_dir, "sam2_overlay.mp4")
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    for obj in PROMPT_OBJECTS:
        os.makedirs(os.path.join(mask_root, obj.key), exist_ok=True)
    os.makedirs(os.path.join(mask_root, "combined"), exist_ok=True)

    for frame_idx, frame_path in enumerate(frame_paths):
        frame = safe_imread(frame_path)
        if frame is None:
            continue
        overlay = frame.copy()
        combined = np.zeros((h, w), dtype=np.uint8)
        masks = video_segments.get(frame_idx, {})
        for obj_id, mask in masks.items():
            obj = obj_map.get(obj_id)
            if obj is None:
                continue
            mask_u8 = (mask > 0).astype(np.uint8) * 255
            combined = np.maximum(combined, mask_u8)
            overlay[mask_u8 > 0] = (
                0.65 * overlay[mask_u8 > 0] + 0.35 * np.array(obj.color, dtype=np.float32)
            ).astype(np.uint8)
            safe_imwrite(os.path.join(mask_root, obj.key, f"{frame_idx:06d}.png"), mask_u8)
        safe_imwrite(os.path.join(mask_root, "combined", f"{frame_idx:06d}.png"), combined)
        cv2.putText(overlay, f"frame {frame_idx}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(overlay)
    writer.release()
    return out_video


def build_output_dir(video_path: str) -> str:
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(OUTPUT_ROOT, f"{video_name}_sam2_{stamp}")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Run SAM2 video segmentation for lower-limb masks.")
    parser.add_argument("--video", required=True, help="input video path")
    parser.add_argument("--prompts-json", default=None, help="reuse saved first-frame prompt masks")
    parser.add_argument("--model-id", default="facebook/sam2-hiera-large", help="Hugging Face SAM2 model id")
    parser.add_argument("--checkpoint", default=None, help="local SAM2 checkpoint path")
    parser.add_argument("--config", default=None, help="local SAM2 config path")
    parser.add_argument("--device", default=None, help="cuda or cpu")
    parser.add_argument("--max-frames", type=int, default=None, help="optional frame limit for testing")
    parser.add_argument("--keep-frames", action="store_true", help="keep extracted oriented frames")
    parser.add_argument("--offload-video-to-cpu", action="store_true", default=True, help="load video frames lazily/offloaded on CPU")
    parser.add_argument("--no-offload-video-to-cpu", action="store_false", dest="offload_video_to_cpu", help="store video frames on GPU")
    parser.add_argument("--offload-state-to-cpu", action="store_true", default=True, help="offload inference state to CPU")
    parser.add_argument("--no-offload-state-to-cpu", action="store_false", dest="offload_state_to_cpu", help="keep inference state on GPU")
    parser.add_argument("--async-loading-frames", action="store_true", default=True, help="use async/lazy frame loading")
    parser.add_argument("--no-async-loading-frames", action="store_false", dest="async_loading_frames", help="disable async/lazy frame loading")
    parser.add_argument("--chunk-size", type=int, default=240, help="frames per SAM2 chunk")
    parser.add_argument("--chunk-overlap", type=int, default=20, help="overlap frames between adjacent chunks")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.video):
        raise FileNotFoundError(args.video)

    output_dir = build_output_dir(args.video)
    frames_dir = os.path.join(output_dir, "oriented_frames")
    os.makedirs(frames_dir, exist_ok=True)

    search_roots = [OUTPUT_ROOT, "tracking_results_sam2_markers", "tracking_results_sam2_range"]
    frame_paths, fps, frame_size, orientation, reused_from = prepare_full_video_frames(
        args.video,
        frames_dir,
        max_frames=args.max_frames,
        search_roots=search_roots,
    )
    first_frame = safe_imread(frame_paths[0])
    if first_frame is None:
        raise RuntimeError("could not load first oriented frame")

    prompt_masks = select_prompt_masks(first_frame, args.prompts_json)
    prompts_path = os.path.join(output_dir, "sam2_prompts.json")
    save_prompts_json(prompts_path, prompt_masks, frame_size, orientation, args.video)

    predictor, device = load_sam2_predictor(args)
    overlay_video = run_sam2_segmentation_chunked(
        predictor,
        device,
        frame_paths,
        prompt_masks,
        working_dir=frames_dir,
        output_dir=output_dir,
        fps=fps,
        offload_video_to_cpu=args.offload_video_to_cpu,
        offload_state_to_cpu=args.offload_state_to_cpu,
        async_loading_frames=args.async_loading_frames,
        chunk_size=args.chunk_size,
        overlap=args.chunk_overlap,
    )

    if not args.keep_frames:
        shutil.rmtree(frames_dir, ignore_errors=True)

    print(f"output dir: {output_dir}")
    if reused_from:
        print(f"reused oriented frames from: {reused_from}")
    print(f"prompts: {prompts_path}")
    print(f"overlay video: {overlay_video}")


if __name__ == "__main__":
    main()
