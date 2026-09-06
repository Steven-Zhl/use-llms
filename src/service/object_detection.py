import base64
import json
import os
import aiofiles
import cv2
import httpx
import numpy as np
from typing import cast
from openai import AsyncOpenAI
from openai.types.shared_params.response_format_json_schema import (
    ResponseFormatJSONSchema,
)
from openai.types.chat.chat_completion_content_part_image_param import (
    ChatCompletionContentPartImageParam,
)

from src.domain.object_detection import (
    ObjectDetectionItem,
    ObjectDetectionResult,
    ObjectDetectionOptions,
)


class ObjectDetectionService:
    AXIS_RANGE: tuple[int, int] = (0, 1000)
    PROMPT_TEMPLATE = (
        "Detect all objects in this image and return the bounding box for each object. "
        "The coordinate system uses a normalized format from {min} to {max} (relative to image width and height, "
        "with the top-left corner as ({min},{min}) and the bottom-right as ({max},{max})), "
        "where x_min/y_min are the top-left and x_max/y_max are the bottom-right. "
        "Please accurately provide the category and a confidence score between 0 and 1 for each object."
    )

    def __init__(self, options: ObjectDetectionOptions) -> None:
        self.client = AsyncOpenAI(
            base_url=options.get("base_url"), api_key=options.get("api_key")
        )
        self.model = options.get("model")
        self.axis_range = options.get("axis_range") or self.AXIS_RANGE
        self.system_prompt: str = options.get(
            "system_prompt"
        ) or self.PROMPT_TEMPLATE.format(
            min=min(self.axis_range), max=max(self.axis_range)
        )

    @staticmethod
    def to_b64_str(image: bytes, mime_type: str) -> str:
        b64 = base64.standard_b64encode(image).decode("utf-8")
        return f"data:{mime_type};base64,{b64}"

    @staticmethod
    async def get_image_bytes(image: bytes | str) -> bytes:
        if isinstance(image, bytes):
            return image
        elif os.path.exists(image):  # 本地文件
            async with aiofiles.open(image, mode="rb") as f:
                return await f.read()
        elif image.startswith("http"):  # URL
            async with httpx.AsyncClient() as client:
                resp = await client.get(image)
                resp.raise_for_status()
                return resp.content
        else:
            raise ValueError("无法解析 image bytes")

    @staticmethod
    async def get_image_url(image: bytes | str, mime_type: str) -> str:
        if isinstance(image, bytes):
            b64 = base64.standard_b64encode(image).decode("utf-8")
            return f"data:{mime_type};base64,{b64}"
        elif os.path.exists(image):  # 本地文件
            async with aiofiles.open(image, mode="rb") as f:
                data = await f.read()
                b64 = base64.standard_b64encode(data).decode("utf-8")
                return f"data:{mime_type};base64,{b64}"
        elif image.startswith("http"):  # URL
            return image
        else:
            raise ValueError("无法解析 image url")

    def draw_boxes(self, image: bytes, result: list[ObjectDetectionItem]) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("无法解析图片 bytes")
        h, w = img.shape[:2]

        # 绘图基础配置
        thickness = max(1, int(min(h, w) / 400))
        font_scale = max(0.5, min(h, w) / 800)
        text_pad = max(4, int(h / 200))

        for item in result:
            bbox = item.get("bbox")
            if not bbox:
                continue

            x1 = int(round(bbox.get("x_min") / max(self.axis_range) * w))
            y1 = int(round(bbox.get("y_min") / max(self.axis_range) * h))
            x2 = int(round(bbox.get("x_max") / max(self.axis_range) * w))
            y2 = int(round(bbox.get("y_max") / max(self.axis_range) * h))
            # Clip to image bounds.
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))
            # Ensure (x1, y1) is the top-left corner.
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1
            # Bounding box: green.
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), thickness)
            # Label text: category + confidence.
            label = f"{item.get("label")} {item.get("confidence"):.2f}"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            # Label background: placed above the bbox, or inside the top if it would overflow.
            ly1 = y1 - th - text_pad if y1 - th - text_pad > 0 else y1 + text_pad
            ly2 = ly1 + th + text_pad
            cv2.rectangle(img, (x1, ly1), (x1 + tw + text_pad, ly2), (0, 255, 0), -1)
            cv2.putText(
                img,
                label,
                (x1 + text_pad // 2, ly1 + th),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                thickness,
                cv2.LINE_AA,
            )
        return img

    def _build_response_format(self) -> ResponseFormatJSONSchema:
        min_val = min(self.axis_range)
        max_val = max(self.axis_range)
        return cast(
            ResponseFormatJSONSchema,
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "detection_result",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "objects": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "label": {"type": "string"},
                                        "bbox": {
                                            "type": "object",
                                            "properties": {
                                                "x_min": {
                                                    "type": "number",
                                                    "minimum": min_val,
                                                    "maximum": max_val,
                                                },
                                                "y_min": {
                                                    "type": "number",
                                                    "minimum": min_val,
                                                    "maximum": max_val,
                                                },
                                                "x_max": {
                                                    "type": "number",
                                                    "minimum": min_val,
                                                    "maximum": max_val,
                                                },
                                                "y_max": {
                                                    "type": "number",
                                                    "minimum": min_val,
                                                    "maximum": max_val,
                                                },
                                            },
                                            "required": [
                                                "x_min",
                                                "y_min",
                                                "x_max",
                                                "y_max",
                                            ],
                                            "additionalProperties": False,
                                        },
                                        "confidence": {
                                            "type": "number",
                                            "minimum": 0.0,
                                            "maximum": 1.0,
                                        },
                                    },
                                    "required": ["label", "bbox", "confidence"],
                                    "additionalProperties": False,
                                },
                            }
                        },
                        "required": ["objects"],
                        "additionalProperties": False,
                    },
                },
            },
        )

    async def run(
        self,
        image: bytes | str,
        mime_type: str = "image/png",
        draw_boxes: bool = False,
    ) -> tuple[ObjectDetectionResult, np.ndarray] | ObjectDetectionResult | None:
        image_url = await self.get_image_url(image, mime_type)

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        ChatCompletionContentPartImageParam(
                            type="image_url",
                            image_url={"url": image_url},
                        ),
                    ],
                },
            ],
            response_format=self._build_response_format(),
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("API 返回内容为空或解析失败")

        result: ObjectDetectionResult = json.loads(content)

        if draw_boxes:
            image_bytes = await self.get_image_bytes(image)
            boxes = self.draw_boxes(image_bytes, result.get("objects"))
            return (result, boxes) if boxes else result
        else:
            return result
