"""
XMem++: Production-level Video Segmentation From Few Annotated Frames

A video segmentation tool that takes a few user-provided segmentation masks
and segments very challenging use cases with minimal human supervision.
"""

__version__ = "1.0.0"

# Re-export main components for easier imports
# These imports work when the package is installed because model, inference, etc.
# are installed as top-level packages
try:
    from model.network import XMem
    from inference.run_on_video import run_on_video, select_k_next_best_annotation_candidates
    from inference.inference_core import InferenceCore
    
    __all__ = [
        "XMem",
        "run_on_video",
        "select_k_next_best_annotation_candidates",
        "InferenceCore",
    ]
except ImportError:
    # If imports fail, the package might not be installed yet
    # This allows the package structure to be validated even before installation
    __all__ = []

