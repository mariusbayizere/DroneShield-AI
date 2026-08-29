"""Reading fusion inputs out of `ModalityOutput`, safely.

The whole point of this module is one refusal: it will **not** fall back to
`ModalityOutput.confidence` when `metadata["presence_probability"]` is
missing. See `src/common/presence.py` -- that fallback is precisely the bug
that makes three "no drone" verdicts fuse to a high threat score. A modality
that does not publish a presence probability is a wiring error, and it raises.
"""

from __future__ import annotations

from src.common.schema import ModalityOutput

PRESENCE_KEY = "presence_probability"

#: Modality names the fusion engine knows how to weight.
RF = "rf"
ACOUSTIC = "acoustic"
VISUAL = "visual"
KNOWN_MODALITIES = (RF, ACOUSTIC, VISUAL)


class MissingPresenceProbability(KeyError):
    """A modality reached fusion without publishing a presence probability."""


def presence_probability(output: ModalityOutput) -> float:
    """P(drone present) for one modality output.

    Raises:
        MissingPresenceProbability: if the modality did not publish one. This
            is deliberate -- guessing from `confidence` inverts the meaning of
            a negative prediction.
        ValueError: if the published value is outside [0, 1].
    """
    if PRESENCE_KEY not in output.metadata:
        raise MissingPresenceProbability(
            f"modality {output.modality!r} emitted no metadata[{PRESENCE_KEY!r}]. "
            "Fusion will not substitute `confidence`: for a negative prediction "
            "that is evidence of ABSENCE, and using it as evidence of presence "
            "inverts the result. Fix the detector."
        )
    value = float(output.metadata[PRESENCE_KEY])
    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"modality {output.modality!r} published {PRESENCE_KEY}={value}, "
            "which is outside [0, 1]"
        )
    return value
