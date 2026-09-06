import argparse
import asyncio
import json
import mimetypes
import cv2

from pathlib import Path
from src.core.config import settings
from src.domain.object_detection import ObjectDetectionOptions
from src.service.object_detection import ObjectDetectionService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Object detection CLI tool powered by VLM"
    )
    parser.add_argument(
        "--image",
        "-i",
        type=str,
        required=True,
        help="Image source, supports local file path or HTTP(S) URL",
    )
    parser.add_argument(
        "--axis_range",
        "--axis-range",
        type=int,
        nargs=2,
        default=None,
        metavar=("MIN", "MAX"),
        help="Coordinate axis range (e.g. 0 1000)",
    )
    parser.add_argument(
        "--system_prompt",
        "--system-prompt",
        type=str,
        default=None,
        help="Custom system prompt for object detection",
    )
    parser.add_argument(
        "--boxes",
        type=str,
        default=None,
        help="Absolute path to save annotated image. Providing this enables box drawing",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    # 模型配置直接使用 pydantic-settings 中的 VLM
    options: ObjectDetectionOptions = {
        "base_url": settings.vlm_api_base_url,
        "api_key": settings.vlm_api_api_key.get_secret_value(),
        "model": settings.vlm_api_model,
        "system_prompt": args.system_prompt,
        "axis_range": tuple(args.axis_range) if args.axis_range else None,
    }

    service = ObjectDetectionService(options)

    # 规范化图片输入与 mime_type
    image_input = args.image
    if not image_input.startswith(("http://", "https://")):
        local_path = Path(image_input).resolve()
        if not local_path.exists():
            raise FileNotFoundError(f"Image file not found: {local_path}")
        image_input = str(local_path)

    mime_type, _ = mimetypes.guess_type(image_input)
    if not mime_type:
        mime_type = "image/png"

    with_boxes = args.boxes is not None
    res = await service.run(
        image=image_input,
        mime_type=mime_type,
        draw_boxes=with_boxes,
    )

    if with_boxes and isinstance(res, tuple):
        result, boxes_img = res
        output_path = Path(args.boxes).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), boxes_img)
        print(f"Annotated image saved to: {output_path}")
    else:
        result = res

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
