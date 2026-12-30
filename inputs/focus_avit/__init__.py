"""Focus-aViT: Training-free focus-map foveation and motion-compensated memory for aViT."""

from .aspect import PadInfo, letterbox_frame, letterbox_mask, slice_active_grid, square_crop_frame, unletterbox_mask
from .mc_canvas import warp_and_gate_canvas
from .planner_bridge import FocusPlanner, PlanOutput
from .quadtree import compile_focus_quadtree, compile_full_16px_boxes

__all__ = [
    "PadInfo",
    "letterbox_frame",
    "letterbox_mask",
    "slice_active_grid",
    "square_crop_frame",
    "unletterbox_mask",
    "warp_and_gate_canvas",
    "FocusPlanner",
    "PlanOutput",
    "compile_focus_quadtree",
    "compile_full_16px_boxes",
]
