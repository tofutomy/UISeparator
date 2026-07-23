from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class LayerKind(StrEnum):
    BACKGROUND = "background"
    PANEL = "panel"
    CONTROL = "control"
    ICON = "icon"
    PROGRESS = "progress"
    BADGE = "badge"
    DECORATION = "decoration"
    TEXT = "text"
    EFFECT = "effect"
    GROUP = "group"
    UNKNOWN = "unknown"


class BlendMode(StrEnum):
    NORMAL = "normal"
    MULTIPLY = "multiply"
    SCREEN = "screen"
    ADD = "add"
    OVERLAY = "overlay"


class NineSliceStatus(StrEnum):
    NONE = "none"
    SUGGESTED = "suggested"
    CONFIRMED = "confirmed"


class Bounds(BaseModel):
    x: int = 0
    y: int = 0
    width: int = Field(ge=0)
    height: int = Field(ge=0)

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height


class Transform(BaseModel):
    translate_x: float = 0.0
    translate_y: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    rotation: float = 0.0


class NineSlice(BaseModel):
    status: NineSliceStatus = NineSliceStatus.NONE
    left: int = 0
    top: int = 0
    right: int = 0
    bottom: int = 0


class TextStyle(BaseModel):
    font_family: str = "Microsoft YaHei"
    font_size: float = 24.0
    color: str = "#FFFFFFFF"
    stroke_color: str = "#00000000"
    stroke_width: float = 0.0
    shadow_color: str = "#00000000"
    shadow_offset_x: float = 0.0
    shadow_offset_y: float = 0.0
    tracking: float = 0.0
    alignment: str = "center"
    bold: bool = False
    italic: bool = False


class TextData(BaseModel):
    content: str = ""
    language: str = "unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    style: TextStyle = Field(default_factory=TextStyle)
    original_reference_asset: str | None = None


class Confidence(BaseModel):
    semantic: float = Field(default=0.0, ge=0.0, le=1.0)
    mask: float = Field(default=0.0, ge=0.0, le=1.0)
    alpha: float = Field(default=0.0, ge=0.0, le=1.0)
    order: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def minimum(self) -> float:
        return min(self.semantic, self.mask, self.alpha, self.order)


class GenerationRecord(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    operation: str
    provider: str
    model: str
    workflow_version: str = "1"
    prompt: str = ""
    seed: int = 0
    parameters: dict[str, object] = Field(default_factory=dict)
    mask_asset: str | None = None
    output_assets: list[str] = Field(default_factory=list)
    status: str = "completed"
    created_at: datetime = Field(default_factory=utc_now)


class TaskRecord(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    operation: str
    status: str = "running"
    message: str = ""
    progress: float | None = Field(default=None, ge=0.0, le=1.0)
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class LayerNode(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    parent_id: str | None = None
    name: str
    kind: LayerKind = LayerKind.UNKNOWN
    bounds: Bounds
    transform: Transform = Field(default_factory=Transform)
    z_index: int = 0
    visible: bool = True
    locked: bool = False
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    blend_mode: BlendMode = BlendMode.NORMAL
    rgba_asset: str | None = None
    mask_asset: str | None = None
    source_asset: str | None = None
    confidence: Confidence = Field(default_factory=Confidence)
    nine_slice: NineSlice = Field(default_factory=NineSlice)
    text: TextData | None = None
    generation_ids: list[str] = Field(default_factory=list)
    pending_review: bool = False
    notes: list[str] = Field(default_factory=list)


class SourceImage(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    role: str = "main"
    asset: str
    original_name: str
    sha256: str
    width: int
    height: int
    alignment: list[float] | None = None


class Canvas(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    color_space: str = "sRGB"
    bit_depth: int = 8


class ModelProfile(BaseModel):
    role: str
    path: str
    provider: str
    version: str = ""


class ProjectManifest(BaseModel):
    schema_version: int = 1
    project_id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    canvas: Canvas
    sources: list[SourceImage] = Field(default_factory=list)
    layers: list[LayerNode] = Field(default_factory=list)
    generations: list[GenerationRecord] = Field(default_factory=list)
    tasks: list[TaskRecord] = Field(default_factory=list)
    model_profiles: list[ModelProfile] = Field(default_factory=list)
    export_settings: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_layer_graph(self) -> ProjectManifest:
        ids = {layer.id for layer in self.layers}
        if len(ids) != len(self.layers):
            raise ValueError("layer ids must be unique")
        for layer in self.layers:
            if layer.parent_id and layer.parent_id not in ids:
                raise ValueError(f"unknown parent layer: {layer.parent_id}")
            if layer.parent_id == layer.id:
                raise ValueError("a layer cannot parent itself")
        return self

    def layer(self, layer_id: str) -> LayerNode:
        for layer in self.layers:
            if layer.id == layer_id:
                return layer
        raise KeyError(layer_id)

    def ordered_layers(self) -> list[LayerNode]:
        return sorted(self.layers, key=lambda layer: layer.z_index)
