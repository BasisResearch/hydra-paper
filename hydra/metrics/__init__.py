"""Scores computed from a circuit's behaviour rather than from its discovery."""

from hydra.metrics.faithfulness import K_PROPORTIONS, circuit_model_distance, circuit_performance_ratio

__all__ = ["K_PROPORTIONS", "circuit_model_distance", "circuit_performance_ratio"]
