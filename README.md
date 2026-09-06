# use-llms

各类大语言模型 (LLM) 与视觉语言模型 (VLM) 应用实践、实验与实用工具集。

---

## 目录

* [use-llms](#use-llms)
  * [目录](#目录)
  * [功能特性](#功能特性)
  * [项目架构](#项目架构)
  * [环境准备](#环境准备)
    * [1. Python 环境](#1-python-环境)
    * [2. 系统依赖 (视频字幕提取需安装)](#2-系统依赖-视频字幕提取需安装)
  * [配置说明](#配置说明)
  * [使用指南](#使用指南)
    * [1. 目标检测 (Object Detection)](#1-目标检测-object-detection)
      * [命令行参数](#命令行参数)
      * [运行示例](#运行示例)
    * [2. 视频硬字幕提取 (Subtitle Extract)](#2-视频硬字幕提取-subtitle-extract)
      * [字幕提取命令行参数](#字幕提取命令行参数)
      * [字幕提取运行示例](#字幕提取运行示例)
  * [代码调用示例](#代码调用示例)
    * [VLM 目标检测服务调用](#vlm-目标检测服务调用)
    * [字幕提取服务调用](#字幕提取服务调用)

---

## 功能特性

- **VLM 目标检测**：利用视觉语言模型以 JSON Schema 严格结构化输出检测目标边界框与置信度，支持归一化坐标映射并使用 OpenCV 绘制可视化标注图。
- **视频硬字幕提取**：基于 PaddleOCR (PP-OCRv6) 与 FFmpeg，按秒抽取视频帧，智能裁剪字幕区域并结合编辑距离算法聚合时间轴，直接导出 SRT 字幕文件。
- **清晰的分层设计**：领域层、核心服务层与命令行交互层解耦，方便将核心服务直接集成到 Web API 或后台任务中。
- **强类型配置管理**：基于 `pydantic-settings` 读取环境配置文件，安全隔离 API 密钥与服务端点。

---

## 项目架构

```text
src/
├── core/
│   └── config.py              # 全局配置 (基于 pydantic-settings 读取 .env)
├── domain/                    # 领域实体与类型定义 (TypedDict / Models)
│   ├── object_detection.py
│   └── subtitle_extract.py
├── service/                  # 核心业务与推理逻辑 (无本地文件 IO 强耦合)
│   ├── object_detection.py    # VLM 目标检测核心服务
│   └── subtitle_extract.py    # PaddleOCR 字幕提取与合并服务
└── cli/                       # 命令行交互层 (参数解析、文件系统读写、终端进度条)
    ├── object_detection.py    # 目标检测 CLI
    └── subtitle_extract.py    # 字幕提取 CLI
```

---

## 环境准备

### 1. Python 环境

- Python >= 3.13
- 推荐使用 [uv](https://docs.astral.sh/uv/) 或虚拟环境：

```bash
# 创建并激活虚拟环境 (Windows PowerShell)
uv venv
.venv\Scripts\activate

# 安装基础依赖
uv sync
```

### 2. 系统依赖 (视频字幕提取需安装)

- **FFmpeg & FFprobe**：需配置在系统环境变量 `PATH` 中。
- **CUDA 环境 (可选)**：若需要 GPU 加速推理，请安装对应的 PyTorch CUDA 版本。

---

## 配置说明

复制环境变量模板文件 [.env.template](.env.template) 为根目录下的 `.env`：

```bash
cp .env.template .env
```

在 `.env` 中填写服务配置：

```env
LLM_API_BASE_URL=https://openrouter.ai/api/v1
LLM_API_API_KEY=sk-your-llm-key
LLM_API_MODEL=deepseek-v4-flash

VLM_API_BASE_URL=https://openrouter.ai/api/v1
VLM_API_API_KEY=sk-your-vlm-key
VLM_API_MODEL=deepseek-v4-flash
```

---

## 使用指南

### 1. 目标检测 (Object Detection)

脚本入口位于 [src/cli/object_detection.py](src/cli/object_detection.py)。支持本地图像或 HTTP(S) URL。

#### 命令行参数

| 参数 | 缩写 | 类型 | 说明 |
| :--- | :--- | :--- | :--- |
| `--image` | `-i` | string | **必填**。图片路径或图片 URL |
| `--boxes` | 无 | string | 可选。保存带有检测框标注图的绝对/相对路径 |
| `--axis_range` | `--axis-range` | int int | 可选。坐标范围（如 `0 1000`），默认 `(0, 1000)` |
| `--system_prompt` | `--system-prompt` | string | 可选。自定义检测提示词 |

#### 运行示例

```bash
# 仅输出检测 JSON 结果
python -m src.cli.object_detection --image https://example.com/demo.jpg

# 检测并将绘制有边界框与类别的图片保存到指定路径
python -m src.cli.object_detection \
  --image ./demo.png \
  --boxes ./annotated.png \
  --axis_range 0 1000
```

---

### 2. 视频硬字幕提取 (Subtitle Extract)

脚本入口位于 [src/cli/subtitle_extract.py](src/cli/subtitle_extract.py)。通过 FFmpeg 流式抽帧送入 PaddleOCR 进行检测与识别，并在提取完成后生成 SRT 字幕文件。

#### 字幕提取命令行参数

| 参数 | 缩写 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `--video` | `-i` | string | **必填** | 输入视频文件路径 |
| `--output` | `-o` | string | 同名 `.srt` | 输出 SRT 字幕文件路径 |
| `--crop-ratio` | `--crop_ratio` | float | `0.3` | 字幕区域裁切比例（底部 `30%`） |
| `--thresh` | 无 | float | `0.8` | 文本识别置信度阈值 |
| `--device` | 无 | string | 自动检测 | 运行设备，如 `cpu` 或 `gpu:0` |

#### 字幕提取运行示例

```bash
# 提取视频硬字幕并自动生成同名 .srt 文件
python -m src.cli.subtitle_extract --video ./sample.mp4

# 指定导出 SRT 路径及裁切比例
python -m src.cli.subtitle_extract \
  --video ./sample.mp4 \
  --output ./subtitles.srt \
  --crop-ratio 0.25 \
  --device gpu:0
```

---

## 代码调用示例

各模块的核心服务已解耦，可直接在其他 Python 代码或 Web 框架（如 FastAPI）中作为依赖引入：

### VLM 目标检测服务调用

```python
import asyncio
from src.core.config import settings
from src.service.object_detection import ObjectDetectionService

async def main():
    service = ObjectDetectionService({
        "base_url": settings.vlm_api_base_url,
        "api_key": settings.vlm_api_api_key.get_secret_value(),
        "model": settings.vlm_api_model,
    })

    # 支持图像 bytes、URL 或本地路径
    result = await service.run("https://example.com/demo.jpg")
    print(result)

asyncio.run(main())
```

### 字幕提取服务调用

```python
from src.service.subtitle_extract import SubtitleExtractService

# 初始化 OCR 服务
service = SubtitleExtractService({
    "crop_bottom_ratio": 0.3,
    "text_rec_score_thresh": 0.8,
})

# frames 为 (second: int, frame: np.ndarray) 的迭代器
# subtitles = service.process_frames(frames)
```
