import argparse
import json
import subprocess
from pathlib import Path
from typing import Generator

import numpy as np
import pysrt
from tqdm import tqdm

from src.domain.subtitle_extract import SubtitleExtractOptions, SubtitleItem, VideoInfo
from src.service.subtitle_extract import SubtitleExtractService


def get_video_info(file: Path) -> VideoInfo:
    """使用 ffprobe 获取视频元信息"""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(file),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(result.stdout)
    video_stream = next(s for s in data["streams"] if s["codec_type"] == "video")

    fps_num, fps_den = map(int, video_stream["r_frame_rate"].split("/"))
    fps = fps_num / fps_den
    width = video_stream["width"]
    height = video_stream["height"]

    nb_frames = video_stream.get("nb_frames")
    if nb_frames is not None:
        frame_count = int(nb_frames)
    else:
        frame_count = int(float(data["format"]["duration"]) * fps)

    return VideoInfo(
        path=file,
        frame_count=frame_count,
        fps=fps,
        duration_second=float(data["format"]["duration"]),
        width=width,
        height=height,
    )


def stream_frames(
    file: Path,
    info: VideoInfo,
) -> Generator[tuple[int, np.ndarray], None, None]:
    """使用 ffmpeg 每秒抽取一帧，yield (秒数, RGB 帧)"""
    w, h = info["width"], info["height"]
    duration = int(info["duration_second"])

    args = [
        "ffmpeg",
        "-hwaccel",
        "cuda",
        "-i",
        str(file),
        "-vf",
        "fps=1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None

    frame_size = w * h * 3
    try:
        for second in range(duration):
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
            yield second, frame
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


def export_srt(subtitles: list[SubtitleItem], output: Path) -> None:
    """将字幕列表导出为本地 SRT 文件"""
    items = [
        pysrt.SubRipItem(
            start=pysrt.SubRipTime(milliseconds=sub["start_time"]),
            end=pysrt.SubRipTime(milliseconds=sub["end_time"]),
            text=sub["content"],
        )
        for sub in subtitles
        if sub.get("start_time") != sub.get("end_time") and len(sub.get("content")) > 1
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    pysrt.SubRipFile(items).save(str(output), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Video hard subtitle extractor powered by PaddleOCR"
    )
    parser.add_argument(
        "--video",
        "-i",
        type=str,
        required=True,
        help="Path to the input video file",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output SRT file path (default: same name and location with .srt extension)",
    )
    parser.add_argument(
        "--crop-ratio",
        "--crop_ratio",
        type=float,
        default=0.3,
        help="Ratio of the bottom area to crop for subtitles (default: 0.3)",
    )
    parser.add_argument(
        "--thresh",
        type=float,
        default=0.8,
        help="Text recognition confidence score threshold (default: 0.8)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run OCR on (e.g. cpu or gpu:0)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_path = (
        Path(args.output).resolve() if args.output else video_path.with_suffix(".srt")
    )

    print(f"Reading video metadata: {video_path}")
    video_info = get_video_info(video_path)
    total_seconds = int(video_info["duration_second"])
    print(
        f"Video resolution: {video_info['width']}x{video_info['height']}, "
        f"FPS: {video_info['fps']:.2f}, Duration: {total_seconds}s"
    )

    options: SubtitleExtractOptions = {
        "crop_bottom_ratio": args.crop_ratio,
        "text_rec_score_thresh": args.thresh,
        "device": args.device,
    }
    service = SubtitleExtractService(options)

    print("Extracting subtitles...")
    frame_stream = tqdm(
        stream_frames(video_path, video_info),
        total=total_seconds,
        desc="Processing frames",
    )
    subtitles = service.process_frames(frame_stream)

    export_srt(subtitles, output_path)
    print(f"Subtitles extracted ({len(subtitles)} items). Saved to: {output_path}")


if __name__ == "__main__":
    main()
