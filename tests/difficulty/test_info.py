"""Feature and knob encodings (docs/06 §8)."""

import math

from envloom.difficulty.info import BIAS_FEATURE, FamilyMeta, encode_features, encode_knobs


def test_encode_features() -> None:
    enc = encode_features({"size": 9, "public": True, "op": "compare", "bad": float("nan")})
    assert enc == {
        BIAS_FEATURE: 1.0,
        "size": math.log(10),
        "public": 1.0,
        "op=compare": 1.0,
    }
    assert encode_features(None) == {BIAS_FEATURE: 1.0}
    assert encode_features({"delta": -3})["delta"] == -math.log(4)


def test_encode_knobs() -> None:
    meta = FamilyMeta(
        knob_directions={
            "scope": "harder_up",
            "hint_level": "harder_down",
            "stated": "harder_down",
        },
        knob_levels={"scope": ["function", "module", "package"]},
    )
    enc = encode_knobs({"scope": "module", "hint_level": 2, "stated": True, "style": "terse"}, meta)
    assert enc == {
        "hint_level": (2.0, "harder_down"),
        "scope": (1.0, "harder_up"),
        "stated": (1.0, "harder_down"),
        "style=terse": (1.0, "unknown"),
    }
