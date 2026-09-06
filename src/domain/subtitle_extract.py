from pathlib import Path
from typing import Optional, TypedDict


class SubtitleItem(TypedDict):
    start_time: int  # 单位 ms
    end_time: int  # 单位 ms
    content: str


class VideoInfo(TypedDict):
    path: Path
    frame_count: int
    fps: float
    duration_second: float
    width: int
    height: int


class SubtitleExtractOptions(TypedDict, total=False):
    crop_bottom_ratio: float  # 字幕区域裁切比例，默认 0.3（底部 30%）
    text_rec_score_thresh: float  # 文本识别置信度阈值
    device: Optional[str]  # "gpu:0" 或 "cpu"
