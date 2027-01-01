from collections.abc import Sequence
from typing import Any

def apply_effects(
    array: Any,
    sample_rate: int,
    effects: Sequence[Sequence[str]],
    channels_first: bool = True,
) -> tuple[Any, int]: ...
def effect_names() -> list[str]: ...
