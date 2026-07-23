"""Core image helpers exposed through a cycle-safe lazy facade."""

from typing import Any

__all__ = [
    "ComponentProposal",
    "compose_project",
    "create_rgba_from_mask",
    "detect_ui_candidates",
    "normalise_image",
]


def __getattr__(name: str) -> Any:
    if name in {"compose_project", "create_rgba_from_mask", "normalise_image"}:
        from uisep.core import image_ops

        return getattr(image_ops, name)
    if name in {"ComponentProposal", "detect_ui_candidates"}:
        from uisep.core import proposals

        return getattr(proposals, name)
    raise AttributeError(name)
