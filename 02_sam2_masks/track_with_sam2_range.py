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

from track_with_sam2_masks import (
    copy_indexed_frames,
    find_reusable_frames,
    get_video_basic_info,
    index_jpg_frames,
)


OUTPUT_ROOT = "tracking_results_sam2_range"
DISPLAY_MAX_WIDTH = 900
DISPLAY_MAX_HEIGHT = 1400


@dataclass
class PromptObject:
    key: str
    label: str
    color: tuple[int, int, int]
    obj_id: int


@dataclass
class FrameRecord:
    global_idx: int
    path: str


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


def seek_to_frame(cap: cv2.VideoCapture, start_frame: int) -> None:
    if start_frame <= 0:
        return
    seek_ok = cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    if not seek_ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for _ in range(start_frame):
            ok, _ = cap.read()
            if not ok:
                break


def extract_frame_range(
    video_path: str,
    temp_dir: str,
    start_frame: int,
    end_frame: int,
) -> tuple[list[FrameRecord], float, tuple[int, int], int, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        cap.release()
        raise RuntimeError("could not determine total frame count")
    if start_frame < 0 or start_frame >= total_frames:
        cap.release()
        raise ValueError(f"start_frame must be in [0, {total_frames - 1}]")
    end_frame = min(end_frame, total_frames - 1)
    if end_frame < start_frame:
        cap.release()
        raise ValueError("end_frame must be >= start_frame")

    orientation = get_video_orientation_degrees(cap)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    seek_to_frame(cap, start_frame)

    frame_records: list[FrameRecord] = []
    frame_size = None
    global_idx = start_frame
    while global_idx <= end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        frame = apply_orientation(frame, orientation)
        if frame_size is None:
            frame_size = (frame.shape[1], frame.shape[0])
        frame_path = os.path.join(temp_dir, f"{global_idx:06d}.jpg")
        safe_imwrite(frame_path, frame)
        frame_records.append(FrameRecord(global_idx=global_idx, path=frame_path))
        global_idx += 1
    cap.release()

    if not frame_records or frame_size is None:
        raise RuntimeError("no frames extracted from the requested range")
    return frame_records, fps, frame_size, orientation, total_frames


def prepare_range_frames(
    video_path: str,
    frames_dir: str,
    start_frame: int,
    end_frame: int,
    search_roots: list[str],
) -> tuple[list[FrameRecord], float, tuple[int, int], int, int, str | None]:
    fps, frame_size, orientation, total_frames = get_video_basic_info(video_path)
    if start_frame < 0 or start_frame >= total_frames:
        raise ValueError(f"start_frame must be in [0, {total_frames - 1}]")
    end_frame = min(end_frame, total_frames - 1)
    if end_frame < start_frame:
        raise ValueError("end_frame must be >= start_frame")
    required_indices = list(range(start_frame, end_frame + 1))
    reusable = find_reusable_frames(video_path, required_indices, search_roots)
    if reusable is not None:
        _, reused_from = reusable
        indexed = index_jpg_frames(reused_from)
        copied_paths = copy_indexed_frames(indexed, required_indices, frames_dir)
        frame_records = [FrameRecord(global_idx=idx, path=path) for idx, path in zip(required_indices, copied_paths)]
        return frame_records, fps, frame_size, orientation, total_frames, reused_from
    frame_records, fps, frame_size, orientation, total_frames = extract_frame_range(
        video_path,
        frames_dir,
        start_frame,
        end_frame,
    )
    return frame_records, fps, frame_size, orientation, total_frames, None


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


def select_prompt_masks(first_frame: np.ndarray, prompts_json: str | None, start_frame: int) -> dict[str, np.ndarray]:
    if prompts_json:
        return load_prompt_masks(prompts_json)

    scale = compute_display_scale(first_frame.shape)
    display_frame = resize_frame(first_frame, scale)
    window_name = f"SAM2 Range Prompt Setup - frame {start_frame}"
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
                f"frame {start_frame} | Paint {current_key} | ENTER confirm | e erase | c clear | [ ] size | q quit",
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
                radius = max(1, int(round(brush_radius / max(scale, 1e-6))))
                cv2.circle(mask, (px, py), radius, value, -1)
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


def save_prompts_json(
    path: str,
    prompt_masks: dict[str, np.ndarray],
    frame_size: tuple[int, int],
    orientation: int,
    video_path: str,
    start_frame: int,
    end_frame: int,
    total_frames: int,
) -> None:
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
            "range_start_frame": int(start_frame),
            "range_end_frame": int(end_frame),
            "video_total_frames": int(total_frames),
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


def make_chunk_frame_dir(frame_records: list[FrameRecord], start_idx: int, end_idx: int, parent_dir: str) -> str:
    start_global = frame_records[start_idx].global_idx
    end_global = frame_records[end_idx - 1].global_idx
    chunk_dir = os.path.join(parent_dir, f"chunk_{start_global:06d}_{end_global:06d}")
    os.makedirs(chunk_dir, exist_ok=True)
    for local_idx, record in enumerate(frame_records[start_idx:end_idx]):
        dst_path = os.path.join(chunk_dir, f"{local_idx:06d}.jpg")
        if not os.path.exists(dst_path):
            link_or_copy(record.path, dst_path)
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


def prepare_output_sinks(output_dir: str, frame_records: list[FrameRecord], fps: float):
    mask_root = os.path.join(output_dir, "masks")
    os.makedirs(mask_root, exist_ok=True)
    for obj in PROMPT_OBJECTS:
        os.makedirs(os.path.join(mask_root, obj.key), exist_ok=True)
    os.makedirs(os.path.join(mask_root, "combined"), exist_ok=True)
    first_frame = safe_imread(frame_records[0].path)
    if first_frame is None:
        raise RuntimeError("could not read first extracted frame")
    h, w = first_frame.shape[:2]
    clip_video = os.path.join(output_dir, "sam2_overlay_range.mp4")
    writer = cv2.VideoWriter(clip_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    return mask_root, writer, clip_video


def write_frame_result(
    record: FrameRecord,
    masks: dict[int, np.ndarray],
    mask_root: str,
    writer: cv2.VideoWriter,
) -> None:
    obj_map = {obj.obj_id: obj for obj in PROMPT_OBJECTS}
    frame = safe_imread(record.path)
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
        safe_imwrite(os.path.join(mask_root, obj.key, f"{record.global_idx:06d}.png"), mask_u8)
    safe_imwrite(os.path.join(mask_root, "combined", f"{record.global_idx:06d}.png"), combined)
    cv2.putText(
        overlay,
        f"global frame {record.global_idx}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    writer.write(overlay)


def run_sam2_segmentation_chunked(
    predictor,
    device: str,
    frame_records: list[FrameRecord],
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
    mask_root, writer, clip_video = prepare_output_sinks(output_dir, frame_records, fps)
    autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()

    total_frames = len(frame_records)
    start_idx = 0
    next_init_masks: dict[int, np.ndarray] | None = None
    written_until = 0

    while start_idx < total_frames:
        end_idx = min(total_frames, start_idx + chunk_size)
        chunk_dir = make_chunk_frame_dir(frame_records, start_idx, end_idx, working_dir)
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

            boundary_local_idx = None if end_idx >= total_frames else max(start_idx, end_idx - overlap)
            boundary_masks: dict[int, np.ndarray] = {}

            for local_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
                inference_state,
                start_frame_idx=0,
                max_frame_num_to_track=end_idx - start_idx,
            ):
                current_idx = start_idx + int(local_frame_idx)
                frame_masks: dict[int, np.ndarray] = {}
                for i, out_obj_id in enumerate(out_obj_ids):
                    mask = (out_mask_logits[i] > 0.0).detach().cpu().numpy()
                    frame_masks[int(out_obj_id)] = np.squeeze(mask).astype(np.uint8)
                if current_idx >= written_until:
                    write_frame_result(frame_records[current_idx], frame_masks, mask_root, writer)
                if boundary_local_idx is not None and current_idx == boundary_local_idx:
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
    return clip_video


def build_output_dir(video_path: str, start_frame: int, end_frame: int) -> str:
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(
        OUTPUT_ROOT,
        f"{video_name}_range_{start_frame:06d}_{end_frame:06d}_{stamp}",
    )
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def save_range_metadata(
    path: str,
    video_path: str,
    start_frame: int,
    end_frame: int,
    total_frames: int,
    fps: float,
    orientation: int,
) -> None:
    payload = {
        "video_path": video_path,
        "range_start_frame": int(start_frame),
        "range_end_frame": int(end_frame),
        "video_total_frames": int(total_frames),
        "fps": float(fps),
        "orientation_meta": int(orientation),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="Run SAM2 only on a selected frame range.")
    parser.add_argument("--video", required=True, help="input video path")
    parser.add_argument("--start-frame", type=int, required=True, help="inclusive global start frame")
    parser.add_argument("--end-frame", type=int, required=True, help="inclusive global end frame")
    parser.add_argument("--prompts-json", default=None, help="reuse saved prompt masks for this range")
    parser.add_argument("--model-id", default="facebook/sam2-hiera-large", help="Hugging Face SAM2 model id")
    parser.add_argument("--checkpoint", default=None, help="local SAM2 checkpoint path")
    parser.add_argument("--config", default=None, help="local SAM2 config path")
    parser.add_argument("--device", default=None, help="cuda or cpu")
    parser.add_argument("--keep-frames", action="store_true", help="keep extracted oriented range frames")
    parser.add_argument("--offload-video-to-cpu", action="store_true", default=True, help="load video frames lazily/offloaded on CPU")
    parser.add_argument("--no-offload-video-to-cpu", action="store_false", dest="offload_video_to_cpu", help="store video frames on GPU")
    parser.add_argument("--offload-state-to-cpu", action="store_true", default=True, help="offload inference state to CPU")
    parser.add_argument("--no-offload-state-to-cpu", action="store_false", dest="offload_state_to_cpu", help="keep inference state on GPU")
    parser.add_argument("--async-loading-frames", action="store_true", default=True, help="use async/lazy frame loading")
    parser.add_argument("--no-async-loading-frames", action="store_false", dest="async_loading_frames", help="disable async/lazy frame loading")
    parser.add_argument("--chunk-size", type=int, default=180, help="frames per SAM2 chunk inside the selected range")
    parser.add_argument("--chunk-overlap", type=int, default=15, help="overlap frames between adjacent chunks")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.video):
        raise FileNotFoundError(args.video)
    if args.end_frame < args.start_frame:
        raise ValueError("end-frame must be >= start-frame")

    output_dir = build_output_dir(args.video, args.start_frame, args.end_frame)
    frames_dir = os.path.join(output_dir, "oriented_range_frames")
    os.makedirs(frames_dir, exist_ok=True)

    search_roots = [OUTPUT_ROOT, "tracking_results_sam2", "tracking_results_sam2_markers"]
    frame_records, fps, frame_size, orientation, total_frames, reused_from = prepare_range_frames(
        args.video,
        frames_dir,
        args.start_frame,
        args.end_frame,
        search_roots,
    )
    first_frame = safe_imread(frame_records[0].path)
    if first_frame is None:
        raise RuntimeError("could not load the first frame of the selected range")

    prompt_masks = select_prompt_masks(first_frame, args.prompts_json, args.start_frame)
    prompts_path = os.path.join(output_dir, "sam2_range_prompts.json")
    save_prompts_json(
        prompts_path,
        prompt_masks,
        frame_size,
        orientation,
        args.video,
        args.start_frame,
        args.end_frame,
        total_frames,
    )
    save_range_metadata(
        os.path.join(output_dir, "range_info.json"),
        args.video,
        args.start_frame,
        args.end_frame,
        total_frames,
        fps,
        orientation,
    )

    predictor, device = load_sam2_predictor(args)
    overlay_video = run_sam2_segmentation_chunked(
        predictor,
        device,
        frame_records,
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
    print(f"range: {args.start_frame} -> {args.end_frame}")
    print(f"prompts: {prompts_path}")
    print(f"overlay video: {overlay_video}")


if __name__ == "__main__":
    main()
