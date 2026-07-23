"""Domain models and project persistence.

The persistence layer imports image helpers which, in turn, use the domain
models.  Keep the package facade lazy so importing ``uisep.domain.models`` does
not eagerly pull ``ProjectStore`` back through that cycle.
"""

from typing import TYPE_CHECKING, Any

from uisep.domain.models import ProjectManifest

if TYPE_CHECKING:
    from uisep.domain.project import ProjectStore

__all__ = ["ProjectManifest", "ProjectStore"]


def __getattr__(name: str) -> Any:
    if name == "ProjectStore":
        from uisep.domain.project import ProjectStore

        return ProjectStore
    raise AttributeError(name)
