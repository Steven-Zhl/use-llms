from typing import Optional, TypedDict


class ObjectDetectionOptions(TypedDict):
    api_key: str
    base_url: str
    model: str
    system_prompt: Optional[str]
    axis_range: Optional[tuple[int, int]]


class ObjectDetectionItemBBox(TypedDict):
    x_min: int | float
    y_min: int | float
    x_max: int | float
    y_max: int | float


class ObjectDetectionItem(TypedDict):
    label: str
    bbox: ObjectDetectionItemBBox
    confidence: float


class ObjectDetectionResult(TypedDict):
    objects: list[ObjectDetectionItem]
