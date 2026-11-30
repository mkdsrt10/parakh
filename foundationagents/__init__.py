"""FoundationAgents: rank today's production records by failure risk with a tabular foundation model."""
from .core import DataError, MissingCheckpoint, analyze, inspection_queue, make_model, parse_labels, prepare, score

__all__ = ["DataError", "MissingCheckpoint", "analyze", "inspection_queue", "make_model", "parse_labels",
           "prepare", "score"]
__version__ = "0.1.0"
