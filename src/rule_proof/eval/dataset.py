from pathlib import Path

import yaml


def load_yaml(path: Path) -> object:
    """Load a YAML file whose root must be a mapping."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Eval file must contain a mapping: {path}")
    return data


def validate_pages(expected: list[int], related: list[int]) -> None:
    """Validate that page labels are positive and unique across both lists."""
    pages = expected + related
    if any(page <= 0 for page in pages):
        raise ValueError("Pages must be positive integers")
    if len(set(pages)) != len(pages):
        raise ValueError("Expected and related pages must be unique and disjoint")


def require_unique_ids(ids: list[str]) -> None:
    """Validate that evaluation case IDs are unique."""
    if len(set(ids)) != len(ids):
        raise ValueError("Case ids must be unique")
