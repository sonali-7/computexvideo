"""Lightweight category priors for layout sampling.

Priors are soft. The solver may violate them when a locked constraint
requires a different shape or size. ``get_prior`` matches the base noun in a
label, so ``"red apple"`` uses the apple prior.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

_COLOR_WORDS = {
    "red",
    "blue",
    "green",
    "yellow",
    "orange",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
    "gray",
    "grey",
    "dark",
    "light",
}
_SIZE_WORDS = {"big", "small", "large", "tiny", "huge", "little"}


class CategoryPrior(BaseModel):
    """Typical aspect ratio and side length for one object category.

    ``min_aspect`` and ``max_aspect`` bound ``width / height``. ``min_size``
    and ``max_size`` bound both sides, in normalized canvas units.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_aspect: float = Field(gt=0)
    max_aspect: float = Field(gt=0)
    min_size: float = Field(gt=0, le=1)
    max_size: float = Field(gt=0, le=1)


# Soft floor on both sides. The sweep's 1.5x box scale followed layouts better,
# and solved boxes were sitting on the old 0.08-0.16 floors (median short side
# 0.12). A hard floor of 0.22, and of 0.28, leaves all 40 satisfiable suite
# specs satisfiable; size_overflow and chain_overflow stay unsatisfiable
# because their locked sizes are already past this.
MIN_SIDE_FLOOR = 0.22

DEFAULT_PRIOR = CategoryPrior(
    min_aspect=0.5,
    max_aspect=2.0,
    min_size=MIN_SIDE_FLOOR,
    max_size=0.45,
)

# aspect = width / height. Wide furniture is above 1; tall objects are below 1.
CATEGORY_PRIORS: dict[str, CategoryPrior] = {
    "apple": CategoryPrior(min_aspect=0.75, max_aspect=1.35, min_size=0.22, max_size=0.28),
    "orange": CategoryPrior(min_aspect=0.8, max_aspect=1.25, min_size=0.22, max_size=0.28),
    "banana": CategoryPrior(min_aspect=1.6, max_aspect=3.5, min_size=0.18, max_size=0.35),
    "cup": CategoryPrior(min_aspect=0.7, max_aspect=1.3, min_size=0.22, max_size=0.28),
    "mug": CategoryPrior(min_aspect=0.7, max_aspect=1.3, min_size=0.22, max_size=0.28),
    "bowl": CategoryPrior(min_aspect=1.1, max_aspect=2.2, min_size=0.22, max_size=0.4),
    "plate": CategoryPrior(min_aspect=1.2, max_aspect=2.4, min_size=0.22, max_size=0.4),
    "bottle": CategoryPrior(min_aspect=0.25, max_aspect=0.6, min_size=0.22, max_size=0.4),
    "book": CategoryPrior(min_aspect=0.65, max_aspect=1.6, min_size=0.22, max_size=0.4),
    "sofa": CategoryPrior(min_aspect=1.6, max_aspect=3.2, min_size=0.22, max_size=0.55),
    "couch": CategoryPrior(min_aspect=1.6, max_aspect=3.2, min_size=0.22, max_size=0.55),
    "chair": CategoryPrior(min_aspect=0.7, max_aspect=1.4, min_size=0.22, max_size=0.42),
    "table": CategoryPrior(min_aspect=1.2, max_aspect=2.6, min_size=0.22, max_size=0.5),
    "lamp": CategoryPrior(min_aspect=0.28, max_aspect=0.7, min_size=0.22, max_size=0.42),
    "plant": CategoryPrior(min_aspect=0.55, max_aspect=1.3, min_size=0.22, max_size=0.4),
    "potted plant": CategoryPrior(min_aspect=0.55, max_aspect=1.2, min_size=0.22, max_size=0.4),
    "dog": CategoryPrior(min_aspect=0.8, max_aspect=1.8, min_size=0.22, max_size=0.45),
    "cat": CategoryPrior(min_aspect=0.7, max_aspect=1.6, min_size=0.22, max_size=0.4),
    "bird": CategoryPrior(min_aspect=0.7, max_aspect=1.6, min_size=0.22, max_size=0.3),
    "car": CategoryPrior(min_aspect=1.5, max_aspect=2.8, min_size=0.22, max_size=0.55),
    "bicycle": CategoryPrior(min_aspect=1.2, max_aspect=2.2, min_size=0.22, max_size=0.5),
    "clock": CategoryPrior(min_aspect=0.8, max_aspect=1.4, min_size=0.22, max_size=0.3),
    "backpack": CategoryPrior(min_aspect=0.55, max_aspect=1.1, min_size=0.22, max_size=0.38),
    "umbrella": CategoryPrior(min_aspect=0.35, max_aspect=1.4, min_size=0.22, max_size=0.45),
    "vase": CategoryPrior(min_aspect=0.35, max_aspect=0.85, min_size=0.22, max_size=0.35),
    "laptop": CategoryPrior(min_aspect=1.2, max_aspect=2.0, min_size=0.22, max_size=0.4),
    "tv": CategoryPrior(min_aspect=1.3, max_aspect=2.2, min_size=0.22, max_size=0.5),
    "bed": CategoryPrior(min_aspect=1.3, max_aspect=2.4, min_size=0.22, max_size=0.6),
    "bench": CategoryPrior(min_aspect=1.8, max_aspect=4.0, min_size=0.22, max_size=0.45),
}


def _words(label: str) -> list[str]:
    cleaned = label.lower().replace("_", " ").replace("-", " ")
    return [word.strip(".,;:") for word in cleaned.split() if word.strip(".,;:")]


def normalize_label(label: str) -> str:
    """Map a phrase to a known category noun, or the leftover words.

    Leading color words are removed. The longest matching suffix wins, so
    ``"potted plant"`` beats ``"plant"``.
    """
    words = [word for word in _words(label) if word not in _COLOR_WORDS and word not in _SIZE_WORDS]
    if not words:
        words = _words(label)
    for length in range(len(words), 0, -1):
        for start in range(0, len(words) - length + 1):
            phrase = " ".join(words[start : start + length])
            if phrase in CATEGORY_PRIORS:
                return phrase
    return " ".join(words)


def get_prior(label: str) -> CategoryPrior:
    """Return the category prior for ``label``, or the neutral default."""
    return CATEGORY_PRIORS.get(normalize_label(label), DEFAULT_PRIOR)


__all__ = [
    "CATEGORY_PRIORS",
    "DEFAULT_PRIOR",
    "MIN_SIDE_FLOOR",
    "CategoryPrior",
    "get_prior",
    "normalize_label",
]
