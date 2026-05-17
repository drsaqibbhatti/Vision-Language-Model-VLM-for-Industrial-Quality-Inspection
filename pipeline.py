from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml
import torch


@dataclass
class RuntimeConfig:
    device: str = "auto"
    dtype: str = "auto"
    seed: int = 42


@dataclass
class ModelConfig:
    clip_model_name: str = "openai/clip-vit-base-patch32"
    llava_model_name: str = "llava-hf/llava-1.5-7b-hf"
    use_llava: bool = False
    use_4bit: bool = False
    clip_checkpoint: str | None = None


@dataclass
class InspectionConfig:
    defect_labels: list[str]
    confidence_threshold: float = 0.30
    detector_mode: str = "opencv"
    cv_output_json: str | None = None


@dataclass
class AppConfig:
    runtime: RuntimeConfig
    models: ModelConfig
    inspection: InspectionConfig


def load_config(path: str | Path = "configs/config.yaml") -> AppConfig:
    path = Path(path)
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    runtime = RuntimeConfig(**data.get("runtime", {}))
    models = ModelConfig(**data.get("models", {}))
    inspection_data = data.get("inspection", {})
    inspection = InspectionConfig(**inspection_data)
    return AppConfig(runtime=runtime, models=models, inspection=inspection)


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(dtype: str = "auto"):
    if dtype == "float16":
        return torch.float16
    if dtype == "bfloat16":
        return torch.bfloat16
    if dtype == "float32":
        return torch.float32
    return torch.float16 if torch.cuda.is_available() else torch.float32
