from __future__ import annotations

import json
import shutil
from pathlib import Path
from uuid import uuid4

from PIL import Image

from uisep.core.image_ops import (
    align_reference,
    create_rgba_from_mask,
    infer_font_size,
    normalise_image,
    safe_slug,
    sha256_file,
    suggest_nine_slice,
)
from uisep.domain.models import (
    Bounds,
    Canvas,
    Confidence,
    GenerationRecord,
    LayerKind,
    LayerNode,
    NineSlice,
    NineSliceStatus,
    ProjectManifest,
    SourceImage,
    TaskRecord,
    TextData,
    TextStyle,
    utc_now,
)

PROJECT_FILENAME = "project.json"


class ProjectStore:
    def __init__(self, root: Path, manifest: ProjectManifest) -> None:
        self.root = root.resolve()
        self.manifest = manifest
        self.dirty = False

    @classmethod
    def create(cls, root: Path, source: Path, name: str | None = None) -> ProjectStore:
        root = root.resolve()
        if root.suffix.lower() != ".uisep":
            root = root.with_name(root.name + ".uisep")
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"project directory is not empty: {root}")
        for folder in ("sources", "references", "layers", "masks", "generated", "thumbs", "cache"):
            (root / folder).mkdir(parents=True, exist_ok=True)
        normalized = root / "sources" / "main.png"
        width, height = normalise_image(source, normalized)
        source_record = SourceImage(
            role="main",
            asset="sources/main.png",
            original_name=source.name,
            sha256=sha256_file(normalized),
            width=width,
            height=height,
        )
        background = LayerNode(
            name="原始背景",
            kind=LayerKind.BACKGROUND,
            bounds=Bounds(x=0, y=0, width=width, height=height),
            z_index=0,
            rgba_asset="sources/main.png",
            source_asset="sources/main.png",
            confidence=Confidence(semantic=1.0, mask=1.0, alpha=1.0, order=1.0),
        )
        manifest = ProjectManifest(
            name=name or source.stem,
            canvas=Canvas(width=width, height=height),
            sources=[source_record],
            layers=[background],
        )
        store = cls(root, manifest)
        store.save()
        return store

    @classmethod
    def load(cls, root_or_manifest: Path) -> ProjectStore:
        path = root_or_manifest.resolve()
        manifest_path = path if path.is_file() else path / PROJECT_FILENAME
        manifest = ProjectManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        return cls(manifest_path.parent, manifest)

    @property
    def manifest_path(self) -> Path:
        return self.root / PROJECT_FILENAME

    @property
    def main_source_path(self) -> Path:
        source = next(item for item in self.manifest.sources if item.role == "main")
        return self.absolute(source.asset)

    def absolute(self, relative: str | None) -> Path:
        if not relative:
            raise ValueError("asset path is empty")
        result = (self.root / relative).resolve()
        if self.root not in result.parents and result != self.root:
            raise ValueError(f"asset escapes project root: {relative}")
        return result

    def relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def save(self) -> None:
        self.manifest.updated_at = utc_now()
        payload = self.manifest.model_dump(mode="json")
        temp = self.manifest_path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.manifest_path)
        self.dirty = False

    def mark_dirty(self) -> None:
        self.dirty = True

    def add_reference(self, source: Path, role: str = "reference") -> SourceImage:
        token = str(uuid4())[:8]
        destination = self.root / "references" / f"{safe_slug(source.stem)}-{token}.png"
        width, height = normalise_image(source, destination)
        with Image.open(self.main_source_path) as main, Image.open(destination) as reference:
            aligned, matrix = align_reference(reference, main)
            aligned.save(destination)
            width, height = aligned.size
        record = SourceImage(
            role=role,
            asset=self.relative(destination),
            original_name=source.name,
            sha256=sha256_file(destination),
            width=width,
            height=height,
            alignment=matrix,
        )
        self.manifest.sources.append(record)
        self.mark_dirty()
        return record

    def add_layer_from_mask(
        self,
        mask: Image.Image,
        name: str,
        kind: LayerKind = LayerKind.UNKNOWN,
        *,
        confidence: Confidence | None = None,
        parent_id: str | None = None,
        pending_review: bool = False,
    ) -> LayerNode:
        with Image.open(self.main_source_path) as source:
            result = create_rgba_from_mask(source, mask)
        if result is None:
            raise ValueError("mask is empty")
        rgba, bounds = result
        layer_id = str(uuid4())
        folder = self.root / "layers" / layer_id
        folder.mkdir(parents=True, exist_ok=True)
        rgba_path = folder / "rgba.png"
        mask_path = self.root / "masks" / f"{layer_id}.png"
        rgba.save(rgba_path)
        mask.convert("L").save(mask_path)
        nine_slice = NineSlice()
        if (
            kind in {LayerKind.PANEL, LayerKind.CONTROL, LayerKind.PROGRESS}
            and bounds.width >= 12
            and bounds.height >= 12
        ):
            left, top, right, bottom = suggest_nine_slice(rgba)
            nine_slice = NineSlice(
                status=NineSliceStatus.SUGGESTED,
                left=left,
                top=top,
                right=right,
                bottom=bottom,
            )
        layer = LayerNode(
            id=layer_id,
            parent_id=parent_id,
            name=name,
            kind=kind,
            bounds=bounds,
            z_index=max((item.z_index for item in self.manifest.layers), default=0) + 1,
            rgba_asset=self.relative(rgba_path),
            mask_asset=self.relative(mask_path),
            source_asset="sources/main.png",
            confidence=confidence or Confidence(semantic=0.5, mask=0.5, alpha=0.5, order=0.5),
            nine_slice=nine_slice,
            pending_review=pending_review,
        )
        self.manifest.layers.append(layer)
        self.mark_dirty()
        return layer

    def replace_layer_mask(self, layer_id: str, mask: Image.Image) -> LayerNode:
        layer = self.manifest.layer(layer_id)
        with Image.open(self.main_source_path) as source:
            result = create_rgba_from_mask(source, mask)
        if result is None:
            raise ValueError("mask is empty")
        rgba, bounds = result
        rgba_path = (
            self.absolute(layer.rgba_asset)
            if layer.rgba_asset
            else self.root / "layers" / layer.id / "rgba.png"
        )
        mask_path = (
            self.absolute(layer.mask_asset) if layer.mask_asset else self.root / "masks" / f"{layer.id}.png"
        )
        rgba_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        rgba.save(rgba_path)
        mask.convert("L").save(mask_path)
        layer.rgba_asset = self.relative(rgba_path)
        layer.mask_asset = self.relative(mask_path)
        layer.bounds = bounds
        self.mark_dirty()
        return layer

    def add_text_layer(
        self,
        content: str,
        bounds: Bounds,
        confidence: float,
        *,
        language: str = "unknown",
        colour: str = "#FFFFFFFF",
    ) -> LayerNode:
        layer = LayerNode(
            name=content[:24] or "文字",
            kind=LayerKind.TEXT,
            bounds=bounds,
            z_index=max((item.z_index for item in self.manifest.layers), default=0) + 1,
            confidence=Confidence(semantic=confidence, mask=confidence, alpha=0.5, order=0.75),
            text=TextData(
                content=content,
                language=language,
                confidence=confidence,
                style=TextStyle(font_size=infer_font_size(bounds), color=colour),
            ),
            pending_review=confidence < 0.75,
        )
        self.manifest.layers.append(layer)
        self.mark_dirty()
        return layer

    def add_group(self, name: str, parent_id: str | None = None) -> LayerNode:
        layer = LayerNode(
            name=name,
            kind=LayerKind.GROUP,
            parent_id=parent_id,
            bounds=Bounds(x=0, y=0, width=0, height=0),
            z_index=max((item.z_index for item in self.manifest.layers), default=0) + 1,
        )
        self.manifest.layers.append(layer)
        self.mark_dirty()
        return layer

    def add_layer_from_rgba(
        self,
        image: Image.Image,
        name: str,
        kind: LayerKind = LayerKind.UNKNOWN,
        *,
        confidence: Confidence | None = None,
        parent_id: str | None = None,
        visible: bool = True,
        pending_review: bool = False,
    ) -> LayerNode:
        from uisep.core.image_ops import mask_bounds

        rgba = image.convert("RGBA")
        canvas_size = (self.manifest.canvas.width, self.manifest.canvas.height)
        if rgba.size == canvas_size:
            full_mask = rgba.getchannel("A")
            bounds = mask_bounds(full_mask)
            if bounds is None:
                raise ValueError("RGBA layer is empty")
            cropped = rgba.crop((bounds.x, bounds.y, bounds.right, bounds.bottom))
        else:
            bounds = Bounds(x=0, y=0, width=rgba.width, height=rgba.height)
            cropped = rgba
            full_mask = Image.new("L", canvas_size, 0)
            full_mask.paste(rgba.getchannel("A"), (0, 0))
        layer_id = str(uuid4())
        folder = self.root / "layers" / layer_id
        folder.mkdir(parents=True, exist_ok=True)
        rgba_path = folder / "rgba.png"
        mask_path = self.root / "masks" / f"{layer_id}.png"
        cropped.save(rgba_path)
        full_mask.save(mask_path)
        layer = LayerNode(
            id=layer_id,
            parent_id=parent_id,
            name=name,
            kind=kind,
            bounds=bounds,
            z_index=max((item.z_index for item in self.manifest.layers), default=0) + 1,
            visible=visible,
            rgba_asset=self.relative(rgba_path),
            mask_asset=self.relative(mask_path),
            confidence=confidence or Confidence(semantic=0.5, mask=0.5, alpha=0.5, order=0.5),
            pending_review=pending_review,
        )
        self.manifest.layers.append(layer)
        self.mark_dirty()
        return layer

    def remove_layer(self, layer_id: str, *, remove_assets: bool = False) -> LayerNode:
        layer = self.manifest.layer(layer_id)
        for child in self.manifest.layers:
            if child.parent_id == layer_id:
                child.parent_id = layer.parent_id
        self.manifest.layers.remove(layer)
        if remove_assets:
            for asset in (layer.rgba_asset, layer.mask_asset):
                if not asset:
                    continue
                path = self.absolute(asset)
                if path.exists() and path.is_file():
                    path.unlink()
        self.mark_dirty()
        return layer

    def start_task(self, operation: str, message: str = "") -> TaskRecord:
        task = TaskRecord(operation=operation, message=message)
        self.manifest.tasks.append(task)
        self.mark_dirty()
        return task

    def finish_task(
        self,
        task: TaskRecord,
        *,
        status: str = "completed",
        warnings: list[str] | None = None,
        error: str | None = None,
    ) -> None:
        task.status = status
        task.progress = 1.0 if status == "completed" else task.progress
        task.warnings.extend(warnings or [])
        task.error = error
        task.completed_at = utc_now()
        self.mark_dirty()

    def add_generation(self, record: GenerationRecord) -> GenerationRecord:
        self.manifest.generations.append(record)
        self.mark_dirty()
        return record

    def update_layer_order(self, ordered_ids: list[str]) -> None:
        mapping = {layer_id: index for index, layer_id in enumerate(ordered_ids)}
        for layer in self.manifest.layers:
            if layer.id in mapping:
                layer.z_index = mapping[layer.id]
        self.mark_dirty()

    def duplicate_generation_asset(self, source: Path, generation_id: str, name: str) -> str:
        destination = self.root / "generated" / generation_id / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        self.mark_dirty()
        return self.relative(destination)
