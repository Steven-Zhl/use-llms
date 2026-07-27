#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""VLM-based object detection CLI tool.

Encodes images as base64, sends them to a vision-language model (via an
OpenAI-compatible endpoint), parses the structured bounding-box response,
and optionally draws the boxes on the image.

Dependencies:
    - openai >= 1.0       # OpenAI-compatible client + structured outputs
    - pydantic >= 2.0     # response schema / validation
    - opencv-python       # image I/O and drawing (cv2)
    - numpy               # transitive cv2 dependency

Usage:
    python object-detection.py -i image.jpg -v --annotate
    OPENAI_API_KEY=sk-... python object-detection.py -i img.png

Notes:
    - Default endpoint is OpenRouter; set --base-url to point elsewhere.
    - Qwen series model uses a 0-1000 normalized coordinate space; adjust X_Y_RANGE
      if switching to a model with a different range (e.g. 0-1).
    - Requires OPENAI_API_KEY in the environment when --api-key is omitted.
"""
from __future__ import annotations

__version__ = "0.1.0"

import base64
import os
from pathlib import Path
import cv2
from pydantic import BaseModel, Field
from openai import OpenAI
from openai.types.chat.chat_completion_content_part_param import ChatCompletionContentPartParam
from openai.types.chat.chat_completion_content_part_image_param import ChatCompletionContentPartImageParam
from openai.types.chat.chat_completion_content_part_text_param import ChatCompletionContentPartTextParam
from argparse import ArgumentParser

# Default configuration. All of these can be overridden via CLI flags.
API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "qwen/qwen3.6-27b"
FILES = []
OUTPUT_RECT_IMAGE = True
# Normalized coordinate range used by the model (Qwen-VL uses 0-1000).
X_Y_RANGE: tuple[float, float] = (0, 1000)
PROMPT = f"Detect all objects in this image and return the bounding box for each object. The coordinate system uses a normalized format from {X_Y_RANGE[0]} to {X_Y_RANGE[1]} (relative to image width and height, with the top-left corner as ({X_Y_RANGE[0]},{X_Y_RANGE[0]}) and the bottom-right as ({X_Y_RANGE[1]},{X_Y_RANGE[1]})), where x_min/y_min are the top-left and x_max/y_max are the bottom-right. Please accurately provide the category and a confidence score between 0 and 1 for each object."
# Supported input image MIME types.
MIME_TYPE_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


class DetectionItemBBox(BaseModel):
    """Bounding box in the model's normalized coordinate system."""
    x_min: float = Field(..., ge=X_Y_RANGE[0], le=X_Y_RANGE[1])
    y_min: float = Field(..., ge=X_Y_RANGE[0], le=X_Y_RANGE[1])
    x_max: float = Field(..., ge=X_Y_RANGE[0], le=X_Y_RANGE[1])
    y_max: float = Field(..., ge=X_Y_RANGE[0], le=X_Y_RANGE[1])


class DetectionItem(BaseModel):
    """A single detected object: label, bounding box and confidence."""
    label: str
    bbox: DetectionItemBBox
    confidence: float = Field(..., ge=0.0, le=1.0)


class DetectionResult(BaseModel):
    """Top-level detection response containing all detected objects."""
    objects: list[DetectionItem]


def encode_image(path: Path) -> tuple[str, str]:
    """Read an image file and return its base64-encoded data and MIME type."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path.as_posix()}")
    suffix = path.suffix.lower()
    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")
    return data, MIME_TYPE_MAP.get(suffix, "image/png")


def run(image_path: Path, client: OpenAI, model: str = MODEL) -> DetectionResult:
    """Run detection on a single image and return the parsed structured result."""
    image_data, media_type = encode_image(image_path)

    response = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    ChatCompletionContentPartImageParam(
                        type="image_url",
                        image_url={"url": f"data:{media_type};base64,{image_data}"},
                    ),
                    ChatCompletionContentPartTextParam(type="text", text=PROMPT),
                ],
            }
        ],
        response_format=DetectionResult,
    )
    parsed = response.choices[0].message.parsed
    assert parsed is not None, "The API returned an unexpected content."
    return parsed


def _bbox_to_pixels(b: DetectionItemBBox, w: int, h: int) -> tuple[int, int, int, int]:
    """Convert a bbox from the model's 0-1000 normalized space to pixel
    coordinates, clipped to the image bounds and ordered as (x1, y1, x2, y2)
    with (x1, y1) being the top-left corner."""
    x1 = int(round(b.x_min / 1000.0 * w))
    y1 = int(round(b.y_min / 1000.0 * h))
    x2 = int(round(b.x_max / 1000.0 * w))
    y2 = int(round(b.y_max / 1000.0 * h))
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
    return x1, y1, x2, y2


def draw_boxes(image_path: str, result: DetectionResult, out_path: str) -> str:
    """Draw the detected bounding boxes on the image and save it to out_path."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Failed to read image (unsupported format or invalid path): {image_path}")
    h, w = img.shape[:2]

    # Adapt line thickness and font size to the image dimensions.
    thickness = max(1, int(min(h, w) / 400))
    font_scale = max(0.5, min(h, w) / 800)
    # Text padding relative to the image height.
    text_pad = max(4, int(h / 200))

    for obj in result.objects:
        x1, y1, x2, y2 = _bbox_to_pixels(obj.bbox, w, h)

        # Bounding box: green.
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), thickness)

        # Label text: category + confidence.
        label = f"{obj.label} {obj.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        # Label background: placed above the bbox, or inside the top if it would overflow.
        ly1 = y1 - th - text_pad if y1 - th - text_pad > 0 else y1 + text_pad
        ly2 = ly1 + th + text_pad
        cv2.rectangle(img, (x1, ly1), (x1 + tw + text_pad, ly2), (0, 255, 0), -1)
        cv2.putText(
            img, label, (x1 + text_pad // 2, ly1 + th),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA,
        )

    cv2.imwrite(out_path, img)
    return out_path


def _print_result(result: DetectionResult) -> None:
    """Print the detection results (used in verbose mode)."""
    objs = result.objects
    print(f"Detected {len(objs)} object(s):")
    for i, obj in enumerate(objs, 1):
        b = obj.bbox
        print(f"  [{i}] {obj.label:<15} "
              f"x=[{b.x_min:.3f}, {b.x_max:.3f}] "
              f"y=[{b.y_min:.3f}, {b.y_max:.3f}]  conf={obj.confidence:.2f}")


if __name__ == '__main__':
    parser = ArgumentParser(description="VLM for object detection")
    parser.add_argument("-k", "--api-key", type=str, default=API_KEY, help="LLM API key")
    parser.add_argument("-u", "--base-url", type=str, default=BASE_URL, help="LLM API base URL")
    parser.add_argument("-m", "--model", type=str, default=MODEL, help="LLM model name")
    parser.add_argument("-i", "--images", nargs="+", type=str, default=FILES, help="Input image paths")
    parser.add_argument("--annotate", action="store_true", default=OUTPUT_RECT_IMAGE,
                        help="Draw bounding boxes on the output image")
    parser.add_argument("-v", "--verbose", action="store_true", default=False, help="Print verbose detection results")
    args = parser.parse_args()

    client = OpenAI(api_key=args.api_key, base_url=args.base_url or None, timeout=30)

    for image_path in args.images:
        print(f"Processing: {image_path}")
        result = run(Path(image_path), client=client, model=args.model)

        if args.verbose:
            _print_result(result)

        if args.annotate:
            annotated_path = str(Path(image_path).with_name(
                Path(image_path).stem + ".annotated" + Path(image_path).suffix))
            draw_boxes(image_path, result, annotated_path)
            print(f"Annotated image saved to: {annotated_path}")
        print(f"Done: {image_path}")
