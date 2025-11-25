"""
XMem++: Production-level Video Segmentation From Few Annotated Frames

A video segmentation tool that takes a few user-provided segmentation masks
and segments very challenging use cases with minimal human supervision.
"""

__version__ = "1.0.0"

# Re-export main components for easier imports
from xmem2.model.network import XMem
from xmem2.inference.run_on_video import run_on_video, select_k_next_best_annotation_candidates
from xmem2.inference.inference_core import InferenceCore

__all__ = [
    "XMem",
    "run_on_video",
    "select_k_next_best_annotation_candidates",
    "InferenceCore",
]

