"""Shared request validation helpers for the REST API."""

from collections.abc import Iterable

from pydantic import BaseModel


def validate_nonblank_text(value: str, field_name: str) -> str:
    """Reject an empty or whitespace-only required text value."""
    if not value.strip():
        raise ValueError(f"{field_name} cannot be empty or whitespace-only.")
    return value


def validate_nonblank_list_entries(
    values: list[str] | None,
    field_name: str,
) -> list[str] | None:
    """Reject empty or whitespace-only items in a string list."""
    if values is not None:
        for index, value in enumerate(values):
            if not value.strip():
                raise ValueError(
                    f"{field_name}[{index}] cannot be empty or whitespace-only."
                )
    return values


def validate_profile_text_fields(
    profiles: Iterable[tuple[str, BaseModel | None]],
) -> None:
    """Reject blank strings and list entries in supplied structured profiles."""
    for profile_name, profile in profiles:
        if profile is None:
            continue
        for field_name, value in profile.model_dump().items():
            qualified_name = f"{profile_name}.{field_name}"
            if isinstance(value, str):
                validate_nonblank_text(value, qualified_name)
            elif isinstance(value, list) and all(
                isinstance(item, str) for item in value
            ):
                validate_nonblank_list_entries(value, qualified_name)
