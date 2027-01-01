"""Evaluation: metrics and float-model report."""
from .float_eval import evaluate_float
from .localisation import localisation_table, worst_patch_on_defect
from .pin_check import pin_cutoff, pin_scores, pin_table
from .metrics import (auroc_by_method, by_orientation, choose_threshold, confusion, operating_point,
                      threshold_sweep)

__all__ = ["evaluate_float", "choose_threshold", "confusion", "operating_point", "threshold_sweep",
           "auroc_by_method", "by_orientation", "localisation_table", "worst_patch_on_defect",
           "pin_cutoff", "pin_scores", "pin_table"]
