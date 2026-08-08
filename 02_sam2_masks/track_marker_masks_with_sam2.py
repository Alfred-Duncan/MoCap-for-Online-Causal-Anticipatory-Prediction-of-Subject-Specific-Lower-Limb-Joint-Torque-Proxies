import argparse
import gc
import json
import os
import shutil
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np
import torch

from track_points_with_masks import normalize_view_name
from track_with_sam2_masks import (
    apply_orientation,
    copy_indexed_frames,
    compute_display_scale,
    ensure_sam2_imports,
    find_reusable_frames,
    get_video_basic_info,
    get_video_orientation_degrees,
    index_jpg_frames,
    resize_frame,
    safe_imread,
    safe_imwrite,
)


OUTPUT_ROOT = "tracking_results_sam2_markers"


@dataclass
class PromptObject:
    key: str
    label: str
    color: tuple[int, int, int]
    obj_id: int


OBJECT_PRESETS = {
    "front": [
        PromptObject("hip_front", "Hip Front", (255, 255, 0), 1),
        PromptObject("knee_front", "Knee Front", (0, 255, 255), 2),
        PromptObject("lace_front", "Lace Front", (255, 128, 0), 3),
        PromptObject("toe_front", "Toe Front", (0, 128, 255), 4),
    ],
    "side": [
        PromptObject("hip_side", "Hip Side", (255, 255, 0), 1),
        PromptObject("knee_side", "Knee Side", (0, 255, 255), 2),
        PromptObject("heel_side", "Heel Side", (255, 128, 0), 3),
        PromptObject("toe_side", "Toe Side", (0, 128, 255), 4),
    ],
}


def ensure_window(window_name: str, frame_shape: tuple[int, int, int]) -> None:
    flags = cv2.WINDOW_NORMAL
    if hasattr(cv2, "WINDOW_KEEPRATIO"):
        flags |= cv2.WINDOW_KEEPRATIO
    cv2.namedWindow(window_name, flags)
    scale = compute_display_scale(frame_shape)
    h, w = frame_shape[:2]
    cv2.resizeWindow(window_name, int(round(w * scale)), int(round(h * scale)))


def select_initial_frame(frame_paths: list[str], global_indices: list[int], view_name: str) -> int | None:
    if not frame_paths:
        return None
    current_idx = 0
    current_frame = safe_imread(frame_paths[current_idx])
    if current_frame is None:
        return None
    window_name = f"Select Init Frame [{view_name}]"
    ensure_window(window_name, current_frame.shape)

    while True:
        scale = compute_display_scale(current_frame.shape)
        canvas = resize_frame(current_frame, scale)
        cv2.putText(canvas, f"Init frame: {global_indices[current_idx]}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(canvas, "a/d: -/+1  z/c: -/+10  ENTER: use this frame  q: quit", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            cv2.destroyWindow(window_name)
            return None
        if key in (13, 10):
            cv2.destroyWindow(window_name)
            return current_idx

        next_idx = current_idx
        if key == ord("a"):
            next_idx -= 1
        elif key == ord("d"):
            next_idx += 1
        elif key == ord("z"):
            next_idx -= 10
        elif key == ord("c"):
            next_idx += 10
        else:
            continue

        next_idx = int(np.clip(next_idx, 0, max(0, len(frame_paths) - 1)))
        if next_idx == current_idx:
            continue
        next_frame = safe_imread(frame_paths[next_idx])
        if next_frame is None:
            continue
        current_idx = next_idx
        current_frame = next_frame


def extract_frames_range(video_path: str, frames_dir: str, start_frame: int, end_frame: int | None) -> tuple[list[str], list[int], float, tuple[int, int], int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    orientation = get_video_orientation_degrees(cap)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok = cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    if not ok:
        cap.release()
        raise RuntimeError(f"could not seek to frame {start_frame}")

    frame_paths: list[str] = []
    global_indices: list[int] = []
    frame_size = None
    current_idx = start_frame
    while cap.isOpened():
        if end_frame is not None and current_idx > end_frame:
            break
        ok, frame = cap.read()
        if not ok:
            break
        frame = apply_orientation(frame, orientation)
        if frame_size is None:
            frame_size = (frame.shape[1], frame.shape[0])
        frame_path = os.path.join(frames_dir, f"{current_idx:06d}.jpg")
        safe_imwrite(frame_path, frame)
        frame_paths.append(frame_path)
        global_indices.append(current_idx)
        current_idx += 1
    cap.release()
    if not frame_paths or frame_size is None:
        raise RuntimeError("no frames extracted from requested range")
    return frame_paths, global_indices, fps, frame_size, orientation


def prepare_marker_frames(
    video_path: str,
    frames_dir: str,
    start_frame: int,
    end_frame: int | None,
    search_roots: list[str],
) -> tuple[list[str], list[int], float, tuple[int, int], int, str | None]:
    fps, frame_size, orientation, total_frames = get_video_basic_info(video_path)
    effective_end = total_frames - 1 if end_frame is None else min(end_frame, total_frames - 1)
    if start_frame < 0 or start_frame >= total_frames:
        raise ValueError(f"start_frame must be in [0, {total_frames - 1}]")
    if effective_end < start_frame:
        raise ValueError("end_frame must be >= start_frame")
    required_indices = list(range(start_frame, effective_end + 1))
    reusable = find_reusable_frames(video_path, required_indices, search_roots)
    if reusable is not None:
        _, reused_from = reusable
        indexed = index_jpg_frames(reused_from)
        frame_paths = copy_indexed_frames(indexed, required_indices, frames_dir)
        return frame_paths, required_indices, fps, frame_size, orientation, reused_from
    frame_paths, global_indices, fps, frame_size, orientation = extract_frames_range(
        video_path,
        frames_dir,
        start_frame,
        end_frame,
    )
    return frame_paths, global_indices, fps, frame_size, orientation, None


def draw_mask_overlays(frame: np.ndarray, prompt_masks: dict[str, np.ndarray], prompt_objects: list[PromptObject]) -> np.ndarray:
    canvas = frame.copy()
    for obj in prompt_objects:
        mask = prompt_masks.get(obj.key)
        if mask is None:
            continue
        active = mask > 0
        canvas[active] = (0.65 * canvas[active] + 0.35 * np.array(obj.color, dtype=np.float32)).astype(np.uint8)
        ys, xs = np.where(active)
        if len(xs) > 0:
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            cv2.rectangle(canvas, (x1, y1), (x2, y2), obj.color, 2)
            cv2.putText(canvas, obj.label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, obj.color, 2)
    return canvas


def load_prompt_masks(
    prompts_json: str,
    prompt_objects: list[PromptObject],
) -> tuple[dict[int, dict[str, np.ndarray]], dict]:
    with open(prompts_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    base_dir = os.path.dirname(prompts_json)
    meta = data.get("_meta", {})
    calibration_masks: dict[int, dict[str, np.ndarray]] = {}

    if "calibration_masks" in data:
        for frame_text, masks_meta in data.get("calibration_masks", {}).items():
            frame_idx = int(frame_text)
            prompt_masks: dict[str, np.ndarray] = {}
            for obj in prompt_objects:
                rel_path = masks_meta.get(obj.key)
                if not rel_path:
                    continue
                mask = safe_imread(os.path.join(base_dir, rel_path))
                if mask is None:
                    raise RuntimeError(f"could not load prompt mask for {obj.key} from {rel_path}")
                if mask.ndim == 3:
                    mask = mask[:, :, 0]
                prompt_masks[obj.key] = (mask > 127).astype(np.uint8) * 255
            if prompt_masks:
                calibration_masks[frame_idx] = prompt_masks
        return calibration_masks, meta

    masks_meta = data.get("prompt_masks", {})
    init_frame = int(meta.get("init_frame", meta.get("start_frame", 0)))
    prompt_masks: dict[str, np.ndarray] = {}
    for obj in prompt_objects:
        rel_path = masks_meta.get(obj.key)
        if not rel_path:
            continue
        mask = safe_imread(os.path.join(base_dir, rel_path))
        if mask is None:
            raise RuntimeError(f"could not load prompt mask for {obj.key} from {rel_path}")
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        prompt_masks[obj.key] = (mask > 127).astype(np.uint8) * 255
    if prompt_masks:
        calibration_masks[init_frame] = prompt_masks
    return calibration_masks, meta


def select_prompt_masks_for_frame(
    frame: np.ndarray,
    prompt_objects: list[PromptObject],
    global_frame_idx: int,
    prompts_json: str | None = None,
) -> dict[str, np.ndarray]:
    if prompts_json:
        calibration_masks, _ = load_prompt_masks(prompts_json, prompt_objects)
        if global_frame_idx not in calibration_masks:
            raise RuntimeError(f"frame {global_frame_idx} not found in prompts json")
        return calibration_masks[global_frame_idx]

    scale = compute_display_scale(frame.shape)
    window_name = "SAM2 Marker Prompt Setup"
    ensure_window(window_name, frame.shape)
    prompt_masks: dict[str, np.ndarray] = {}
    brush_radius = max(8, int(round(16 * scale)))
    drawing = {"active": False, "erase": False}

    def render(current_obj: PromptObject | None, current_mask: np.ndarray | None) -> np.ndarray:
        merged = {k: v.copy() for k, v in prompt_masks.items()}
        if current_obj is not None and current_mask is not None:
            merged[current_obj.key] = current_mask
        canvas = draw_mask_overlays(frame, merged, prompt_objects)
        disp = resize_frame(canvas, scale)
        if current_obj is not None:
            text = f"Frame {global_frame_idx} | Paint {current_obj.label} | ENTER confirm | s skip | e erase | c clear | [ ] size | q quit"
            cv2.putText(disp, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, current_obj.color, 2)
        return disp

    def make_mouse_callback(mask: np.ndarray):
        def _callback(event, x, y, flags, param):
            nonlocal brush_radius
            px = int(np.clip(round(x / scale), 0, frame.shape[1] - 1))
            py = int(np.clip(round(y / scale), 0, frame.shape[0] - 1))
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing["active"] = True
            elif event == cv2.EVENT_LBUTTONUP:
                drawing["active"] = False
            elif event == cv2.EVENT_MOUSEMOVE and not drawing["active"]:
                return
            if drawing["active"] or event == cv2.EVENT_LBUTTONDOWN:
                value = 0 if drawing["erase"] else 255
                radius = max(1, int(round(brush_radius / max(scale, 1e-6))))
                cv2.circle(mask, (px, py), radius, value, -1)
        return _callback

    for obj in prompt_objects:
        current_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        drawing["active"] = False
        drawing["erase"] = False
        cv2.setMouseCallback(window_name, make_mouse_callback(current_mask))
        while True:
            cv2.imshow(window_name, render(obj, current_mask))
            key = cv2.waitKey(16) & 0xFF
            if key == ord("q"):
                cv2.destroyWindow(window_name)
                raise RuntimeError("prompt setup cancelled")
            if key == ord("s"):
                break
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


def save_prompts_json(
    path: str,
    calibration_masks: dict[int, dict[str, np.ndarray]],
    prompt_objects: list[PromptObject],
    frame_size: tuple[int, int],
    orientation: int,
    video_path: str,
    start_frame: int,
    end_frame: int | None,
    init_frame: int,
) -> None:
    mask_dir = os.path.splitext(path)[0] + "_prompt_masks"
    os.makedirs(mask_dir, exist_ok=True)
    mask_map_by_frame: dict[str, dict[str, str]] = {}
    for frame_idx, prompt_masks in sorted(calibration_masks.items()):
        frame_map: dict[str, str] = {}
        frame_subdir = os.path.join(mask_dir, f"{frame_idx:06d}")
        os.makedirs(frame_subdir, exist_ok=True)
        for obj in prompt_objects:
            mask = prompt_masks.get(obj.key)
            if mask is None:
                continue
            filename = f"{obj.key}.png"
            safe_imwrite(os.path.join(frame_subdir, filename), mask)
            frame_map[obj.key] = os.path.join(os.path.basename(mask_dir), f"{frame_idx:06d}", filename)
        if frame_map:
            mask_map_by_frame[f"{frame_idx:06d}"] = frame_map
    payload = {
        "_meta": {
            "video_path": video_path,
            "frame_width": int(frame_size[0]),
            "frame_height": int(frame_size[1]),
            "orientation_meta": int(orientation),
            "start_frame": int(start_frame),
            "end_frame": None if end_frame is None else int(end_frame),
            "init_frame": int(init_frame),
            "calibration_frames": sorted(int(idx) for idx in calibration_masks.keys()),
        },
        "calibration_masks": mask_map_by_frame,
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


def initialize_chunk_prompts(
    predictor,
    inference_state,
    prompt_objects: list[PromptObject],
    calibration_masks_local: dict[int, dict[str, np.ndarray]],
    init_masks: dict[int, np.ndarray] | None,
) -> None:
    frame_zero_prompts = calibration_masks_local.get(0, {})
    for obj in prompt_objects:
        mask = frame_zero_prompts.get(obj.key)
        if mask is None and init_masks is not None:
            mask = init_masks.get(obj.obj_id)
        if mask is None:
            continue
        predictor.add_new_mask(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=obj.obj_id,
            mask=(mask > 0).astype(np.uint8),
        )
    for local_frame_idx, prompt_masks in sorted(calibration_masks_local.items()):
        if local_frame_idx == 0:
            continue
        for obj in prompt_objects:
            mask = prompt_masks.get(obj.key)
            if mask is None:
                continue
            predictor.add_new_mask(
                inference_state=inference_state,
                frame_idx=local_frame_idx,
                obj_id=obj.obj_id,
                mask=(mask > 0).astype(np.uint8),
            )


def prepare_output_sinks(output_dir: str, frame_paths: list[str], fps: float, prompt_objects: list[PromptObject]):
    mask_root = os.path.join(output_dir, "masks")
    os.makedirs(mask_root, exist_ok=True)
    for obj in prompt_objects:
        os.makedirs(os.path.join(mask_root, obj.key), exist_ok=True)
    os.makedirs(os.path.join(mask_root, "combined"), exist_ok=True)
    first_frame = safe_imread(frame_paths[0])
    if first_frame is None:
        raise RuntimeError("could not read first extracted frame")
    h, w = first_frame.shape[:2]
    out_video = os.path.join(output_dir, "sam2_marker_overlay.mp4")
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps if fps > 0 else 30.0, (w, h))
    return mask_root, writer, out_video


def write_frame_result(
    global_frame_idx: int,
    frame_path: str,
    masks: dict[int, np.ndarray],
    mask_root: str,
    writer: cv2.VideoWriter,
    prompt_objects: list[PromptObject],
) -> None:
    obj_map = {obj.obj_id: obj for obj in prompt_objects}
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
        overlay[mask_u8 > 0] = (0.65 * overlay[mask_u8 > 0] + 0.35 * np.array(obj.color, dtype=np.float32)).astype(np.uint8)
        safe_imwrite(os.path.join(mask_root, obj.key, f"{global_frame_idx:06d}.png"), mask_u8)
    safe_imwrite(os.path.join(mask_root, "combined", f"{global_frame_idx:06d}.png"), combined)
    cv2.putText(overlay, f"frame {global_frame_idx}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    writer.write(overlay)


def make_chunk_frame_dir(frame_paths: list[str], start_idx: int, end_idx: int, parent_dir: str) -> str:
    chunk_dir = os.path.join(parent_dir, f"chunk_{start_idx:06d}_{end_idx - 1:06d}")
    os.makedirs(chunk_dir, exist_ok=True)
    for local_idx, src_path in enumerate(frame_paths[start_idx:end_idx]):
        dst_path = os.path.join(chunk_dir, f"{local_idx:06d}.jpg")
        if not os.path.exists(dst_path):
            try:
                os.link(src_path, dst_path)
            except Exception:
                shutil.copy2(src_path, dst_path)
    return chunk_dir


def run_sam2_marker_tracking(
    predictor,
    device: str,
    frame_paths: list[str],
    global_indices: list[int],
    prompt_objects: list[PromptObject],
    calibration_masks_by_frame: dict[int, dict[str, np.ndarray]],
    working_dir: str,
    output_dir: str,
    fps: float,
    offload_video_to_cpu: bool,
    offload_state_to_cpu: bool,
    async_loading_frames: bool,
    chunk_size: int,
    overlap: int,
) -> str:
    mask_root, writer, out_video = prepare_output_sinks(output_dir, frame_paths, fps, prompt_objects)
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
            chunk_calibration_masks: dict[int, dict[str, np.ndarray]] = {}
            for global_frame_idx, prompt_masks in calibration_masks_by_frame.items():
                if global_frame_idx < global_indices[start_idx] or global_frame_idx > global_indices[end_idx - 1]:
                    continue
                local_frame_idx = global_frame_idx - global_indices[start_idx]
                chunk_calibration_masks[local_frame_idx] = prompt_masks
            initialize_chunk_prompts(
                predictor,
                inference_state,
                prompt_objects,
                chunk_calibration_masks,
                next_init_masks,
            )

            boundary_local_idx = None if end_idx >= total_frames else max(start_idx, end_idx - overlap)
            boundary_masks: dict[int, np.ndarray] = {}

            for local_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
                inference_state,
                start_frame_idx=0,
                max_frame_num_to_track=end_idx - start_idx,
            ):
                global_list_idx = start_idx + int(local_frame_idx)
                frame_masks: dict[int, np.ndarray] = {}
                for i, out_obj_id in enumerate(out_obj_ids):
                    mask = (out_mask_logits[i] > 0.0).detach().cpu().numpy()
                    frame_masks[int(out_obj_id)] = np.squeeze(mask).astype(np.uint8)
                if global_list_idx >= written_until:
                    write_frame_result(
                        global_indices[global_list_idx],
                        frame_paths[global_list_idx],
                        frame_masks,
                        mask_root,
                        writer,
                        prompt_objects,
                    )
                if boundary_local_idx is not None and global_list_idx == boundary_local_idx:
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


def build_output_dir(video_path: str, view_name: str, start_frame: int, end_frame: int | None) -> str:
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    end_text = "end" if end_frame is None else f"{end_frame:06d}"
    output_dir = os.path.join(OUTPUT_ROOT, f"{base_name}_{view_name}_{start_frame:06d}_{end_text}_{stamp}")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Track 4 manually painted marker masks with SAM2.")
    parser.add_argument("--video", required=True, help="input video path")
    parser.add_argument("--view", required=True, help="front/side or 正面/侧面")
    parser.add_argument("--prompts-json", default=None, help="reuse saved first-frame marker prompt masks")
    parser.add_argument("--model-id", default="facebook/sam2-hiera-large", help="Hugging Face SAM2 model id")
    parser.add_argument("--checkpoint", default=None, help="local SAM2 checkpoint path")
    parser.add_argument("--config", default=None, help="local SAM2 config path")
    parser.add_argument("--device", default=None, help="cuda or cpu")
    parser.add_argument("--start-frame", type=int, default=0, help="global start frame")
    parser.add_argument("--end-frame", type=int, default=None, help="global end frame, inclusive")
    parser.add_argument("--reset-frames", default=None, help="additional global frames for manual re-annotation, comma-separated")
    parser.add_argument("--keep-frames", action="store_true", help="keep extracted oriented frames")
    parser.add_argument("--offload-video-to-cpu", action="store_true", default=True, help="load video frames lazily/offloaded on CPU")
    parser.add_argument("--no-offload-video-to-cpu", action="store_false", dest="offload_video_to_cpu", help="store video frames on GPU")
    parser.add_argument("--offload-state-to-cpu", action="store_true", default=True, help="offload inference state to CPU")
    parser.add_argument("--no-offload-state-to-cpu", action="store_false", dest="offload_state_to_cpu", help="keep inference state on GPU")
    parser.add_argument("--async-loading-frames", action="store_true", default=True, help="use async/lazy frame loading")
    parser.add_argument("--no-async-loading-frames", action="store_false", dest="async_loading_frames", help="disable async/lazy frame loading")
    parser.add_argument("--chunk-size", type=int, default=180, help="frames per SAM2 chunk")
    parser.add_argument("--chunk-overlap", type=int, default=15, help="overlap frames between adjacent chunks")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.video):
        raise FileNotFoundError(args.video)
    view_name = normalize_view_name(args.view)
    if view_name not in OBJECT_PRESETS:
        raise ValueError("view must be front/side or 正面/侧面")
    if args.end_frame is not None and args.end_frame < args.start_frame:
        raise ValueError("end-frame must be >= start-frame")
    reset_frames: list[int] = []
    if args.reset_frames:
        reset_frames = sorted({int(item.strip()) for item in args.reset_frames.split(",") if item.strip()})

    prompt_objects = OBJECT_PRESETS[view_name]
    output_dir = build_output_dir(args.video, view_name, args.start_frame, args.end_frame)
    frames_dir = os.path.join(output_dir, "oriented_frames")
    os.makedirs(frames_dir, exist_ok=True)

    search_roots = [OUTPUT_ROOT, "tracking_results_sam2", "tracking_results_sam2_range"]
    frame_paths, global_indices, fps, frame_size, orientation, reused_from = prepare_marker_frames(
        args.video,
        frames_dir,
        args.start_frame,
        args.end_frame,
        search_roots,
    )
    actual_start_frame = args.start_frame
    calibration_masks_by_frame: dict[int, dict[str, np.ndarray]]
    if args.prompts_json is None:
        selected_local_idx = select_initial_frame(frame_paths, global_indices, view_name)
        if selected_local_idx is None:
            raise RuntimeError("init frame selection cancelled")
        frame_paths = frame_paths[selected_local_idx:]
        global_indices = global_indices[selected_local_idx:]
        actual_start_frame = global_indices[0]
        calibration_masks_by_frame = {}
        first_frame = safe_imread(frame_paths[0])
        if first_frame is None:
            raise RuntimeError("could not load first oriented frame")
        calibration_masks_by_frame[actual_start_frame] = select_prompt_masks_for_frame(
            first_frame,
            prompt_objects,
            actual_start_frame,
        )
        for reset_frame in reset_frames:
            if reset_frame <= actual_start_frame:
                continue
            if args.end_frame is not None and reset_frame > args.end_frame:
                continue
            if reset_frame not in global_indices:
                continue
            local_idx = global_indices.index(reset_frame)
            reset_frame_img = safe_imread(frame_paths[local_idx])
            if reset_frame_img is None:
                continue
            calibration_masks_by_frame[reset_frame] = select_prompt_masks_for_frame(
                reset_frame_img,
                prompt_objects,
                reset_frame,
            )
    else:
        calibration_masks_by_frame, prompts_meta = load_prompt_masks(args.prompts_json, prompt_objects)
        if not calibration_masks_by_frame:
            raise RuntimeError("no calibration masks found in prompts json")
        actual_start_frame = min(calibration_masks_by_frame.keys())
        valid_frames = set(global_indices)
        calibration_masks_by_frame = {k: v for k, v in calibration_masks_by_frame.items() if k in valid_frames}
        if not calibration_masks_by_frame:
            raise RuntimeError("no calibration masks fall within the requested frame range")
        first_local_idx = global_indices.index(actual_start_frame)
        frame_paths = frame_paths[first_local_idx:]
        global_indices = global_indices[first_local_idx:]
    prompts_path = os.path.join(output_dir, "sam2_marker_prompts.json")
    save_prompts_json(
        prompts_path,
        calibration_masks_by_frame,
        prompt_objects,
        frame_size,
        orientation,
        args.video,
        actual_start_frame,
        args.end_frame,
        actual_start_frame,
    )

    predictor, device = load_sam2_predictor(args)
    overlay_video = run_sam2_marker_tracking(
        predictor,
        device,
        frame_paths,
        global_indices,
        prompt_objects,
        calibration_masks_by_frame,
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
    print(f"actual start frame: {actual_start_frame}")
    print(f"calibration frames: {sorted(calibration_masks_by_frame.keys())}")
    print(f"prompts: {prompts_path}")
    print(f"overlay video: {overlay_video}")


if __name__ == "__main__":
    main()
