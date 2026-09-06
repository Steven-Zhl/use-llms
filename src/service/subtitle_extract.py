import cv2
import numpy as np
import torch
from typing import Iterable, Optional
from paddleocr import PaddleOCR
from paddlex.inference.pipelines.ocr.result import OCRResult
from src.domain.subtitle_extract import SubtitleExtractOptions, SubtitleItem


class SubtitleExtractService:
    DEFAULT_CROP_BOTTOM_RATIO = 0.3
    DEFAULT_TEXT_REC_SCORE_THRESH = 0.8

    def __init__(self, options: Optional[SubtitleExtractOptions] = None) -> None:
        opts = options or {}
        self.crop_bottom_ratio = opts.get(
            "crop_bottom_ratio", self.DEFAULT_CROP_BOTTOM_RATIO
        )
        self.text_rec_score_thresh = opts.get(
            "text_rec_score_thresh", self.DEFAULT_TEXT_REC_SCORE_THRESH
        )
        device = opts.get("device")
        if not device:
            device = "gpu:0" if torch.cuda.is_available() else "cpu"

        self.ocr = PaddleOCR(
            text_detection_model_name="PP-OCRv6_medium_det",
            text_recognition_model_name="PP-OCRv6_medium_rec",
            engine="transformers",
            device=device,
            use_doc_orientation_classify=False,  # 文档方向分类
            use_doc_unwarping=False,  # 文本图像矫正
            use_textline_orientation=True,  # 文本行方向分类
            text_rec_score_thresh=self.text_rec_score_thresh,
        )

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """转为灰度并裁切底部区域（默认底部 30% 字幕区域）"""
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        h, _ = gray.shape
        start_y = int(h * (1.0 - self.crop_bottom_ratio))
        return gray[start_y:h, :]

    @staticmethod
    def parse_ocr_result(predict_result: list[OCRResult]) -> Optional[str]:
        """从 PaddleOCR 结果中提取文本，无文本返回 None"""
        chunks: list[str] = []
        for chunk in predict_result:
            if texts := chunk.get("rec_texts"):
                chunks.extend(texts)
        result = " ".join(t.strip() for t in chunks)
        return result if result.strip() else None

    @staticmethod
    def edit_distance(a: str, b: str) -> int:
        """计算两个字符串的编辑距离（Levenshtein distance）"""
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        curr = [0] * (len(b) + 1)
        for i, ca in enumerate(a, 1):
            curr[0] = i
            for j, cb in enumerate(b, 1):
                curr[j] = (
                    prev[j - 1]
                    if ca == cb
                    else 1 + min(prev[j], curr[j - 1], prev[j - 1])
                )
            prev, curr = curr, prev
        return prev[-1]

    def should_merge(self, a: str, b: str) -> bool:
        """判断两段 OCR 文本是否应视为同一条字幕"""
        dist = self.edit_distance(a, b)
        threshold = max(2, int(min(len(a), len(b)) * 0.3))
        return dist <= threshold

    def extract_text_from_frame(self, frame: np.ndarray) -> Optional[str]:
        """对单帧做预处理、OCR 推理并解析出识别文本"""
        processed_frame = self.preprocess_frame(frame)
        ocr_result = self.ocr.predict(processed_frame)
        return self.parse_ocr_result(ocr_result)

    def process_frames(
        self,
        frames: Iterable[tuple[int, np.ndarray]],
    ) -> list[SubtitleItem]:
        """处理逐秒视频帧流，识别字幕并合并时间轴"""
        subtitle_result: list[SubtitleItem] = []
        subtitle_buffer: Optional[SubtitleItem] = None

        for second, frame in frames:
            text = self.extract_text_from_frame(frame)
            if text is None:
                continue

            current_ms = second * 1000
            if subtitle_buffer is None:
                subtitle_buffer = SubtitleItem(
                    start_time=current_ms,
                    end_time=current_ms,
                    content=text,
                )
            elif self.should_merge(text, subtitle_buffer["content"]):
                subtitle_buffer["end_time"] = current_ms
            else:
                subtitle_buffer["end_time"] = current_ms
                subtitle_result.append(subtitle_buffer)
                subtitle_buffer = SubtitleItem(
                    start_time=current_ms,
                    end_time=current_ms,
                    content=text,
                )

        if subtitle_buffer is not None:
            subtitle_result.append(subtitle_buffer)

        return subtitle_result
