"""Arabic-Indic handwritten number recognition package."""

from __future__ import annotations

__version__ = "1.0.0"

# The ONLY class mapping used across the project. Index == integer label.
ARABIC_DIGITS: tuple[str, ...] = ("٠", "١", "٢", "٣", "٤", "٥", "٦", "٧", "٨", "٩")
NUM_CLASSES: int = len(ARABIC_DIGITS)


def to_arabic_digits(labels: list[int] | tuple[int, ...]) -> str:
    """Convert integer labels (0-9) to the Arabic-Indic display string."""
    try:
        return "".join(ARABIC_DIGITS[int(label)] for label in labels)
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Labels must be integers in [0, 9]; got {labels!r}") from exc
