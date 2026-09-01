"""Causal estimands scored from PCI's sampling machinery."""

from hydra.estimands.mediation import (
    EffectSample,
    natural_indirect_effect,
    nie_plus_pie,
    pure_indirect_effect,
)

# Short aliases matching how NIE/PIE are written in the literature
nie = natural_indirect_effect
pie = pure_indirect_effect

__all__ = [
    "natural_indirect_effect",
    "pure_indirect_effect",
    "nie_plus_pie",
    "nie",
    "pie",
    "EffectSample",
]
