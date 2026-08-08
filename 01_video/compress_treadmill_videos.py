from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def ffprobe_json(video_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration,size:stream=index,codec_type,width,height,avg_frame_rate,bit_rate:stream_side_data=rotation",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def parse_rate(rate: str) -> float:
    if "/" in rate:
        a, b = rate.split("/", 1)
        if float(b) == 0:
            return 0.0
        return float(a) / float(b)
    return float(rate)


def find_video_stream(info: dict) -> dict:
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video" and stream.get("width") and stream.get("height"):
            return stream
    raise RuntimeError("video stream not found")


def format_mb(num_bytes: int | float) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def build_scale_filter(max_side: int) -> str:
    return (
        f"scale='if(gte(iw,ih),min(iw,{max_side}),-2)':'if(gte(ih,iw),min(ih,{max_side}),-2)':"
        "force_original_aspect_ratio=decrease"
    )


def compress_video(
    input_path: Path,
    output_path: Path,
    max_side: int,
    video_bitrate_k: int,
    audio_bitrate_k: int,
    preset: str,
) -> None:
    scale_filter = build_scale_filter(max_side)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-pix_fmt",
        "yuv420p",
        "-vf",
        scale_filter,
        "-b:v",
        f"{video_bitrate_k}k",
        "-maxrate",
        f"{int(video_bitrate_k * 1.3)}k",
        "-bufsize",
        f"{int(video_bitrate_k * 2.6)}k",
        "-c:a",
        "aac",
        "-b:a",
        f"{audio_bitrate_k}k",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(r"E:\Alfred\Desktop\新学期动力学任务\跑步机测试"),
    )
    parser.add_argument("--max-side", type=int, default=1920)
    parser.add_argument("--video-bitrate-k", type=int, default=5500)
    parser.add_argument("--audio-bitrate-k", type=int, default=128)
    parser.add_argument("--preset", default="medium")
    args = parser.parse_args()

    video_dir = args.base_dir / "视频"
    output_dir = args.base_dir / "压缩视频"
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = [
        video_dir / "正面" / "2026-04-27 151652.mov",
        video_dir / "侧面" / "VID_20260427_152233.mp4",
    ]

    summary: list[dict] = []
    for input_path in videos:
        if not input_path.exists():
            raise FileNotFoundError(input_path)
        info = ffprobe_json(input_path)
        video_stream = find_video_stream(info)
        fps = parse_rate(video_stream.get("avg_frame_rate", "0/1"))
        duration = float(info["format"]["duration"])
        input_size = int(info["format"]["size"])

        output_name = f"{input_path.stem}_compressed_{args.max_side}px_{args.video_bitrate_k}k.mp4"
        output_path = output_dir / output_name

        print(f"compressing: {input_path.name}")
        print(
            f"  source: {video_stream['width']}x{video_stream['height']}  "
            f"{fps:.3f} fps  {format_mb(input_size)}  {duration:.1f}s"
        )
        compress_video(
            input_path=input_path,
            output_path=output_path,
            max_side=args.max_side,
            video_bitrate_k=args.video_bitrate_k,
            audio_bitrate_k=args.audio_bitrate_k,
            preset=args.preset,
        )

        out_info = ffprobe_json(output_path)
        out_stream = find_video_stream(out_info)
        out_size = int(out_info["format"]["size"])
        print(
            f"  output: {out_stream['width']}x{out_stream['height']}  "
            f"{format_mb(out_size)}"
        )

        summary.append(
            {
                "input": str(input_path),
                "output": str(output_path),
                "source_size_bytes": input_size,
                "output_size_bytes": out_size,
                "source_width": int(video_stream["width"]),
                "source_height": int(video_stream["height"]),
                "output_width": int(out_stream["width"]),
                "output_height": int(out_stream["height"]),
                "fps": fps,
                "duration_s": duration,
            }
        )

    summary_path = output_dir / "compression_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()
