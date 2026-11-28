# projects/targets/src/targets/__init__.py

from .cli import (
    deduplicate_binding_sites,
    detect_binding_sites,
    download_pdbs,
    resolve_binding_sites,
)

__all__ = [
    "deduplicate_binding_sites",
    "detect_binding_sites",
    "download_pdbs",
    "resolve_binding_sites",
]
