"""Credential-side K3 trial producer."""

from .normalizer import NormalizationError, TrialNormalizer

from .evaluator import compare_stage_a, evaluate
from .fixture import generate_fixture, render_trace
from .harness import InertHarness, ToolRejected
from .receipt import build_fresh_green_receipt
from .cost import compute_stage_a_maximum, validate_stage_a_bound
from .manifest import verify_manifest
from .stage_a_runner import StageAProtocolError, run_stage_a

__all__ = [
    "NormalizationError", "TrialNormalizer", "compare_stage_a", "evaluate", "generate_fixture",
    "render_trace", "InertHarness", "ToolRejected", "build_fresh_green_receipt",
    "compute_stage_a_maximum", "validate_stage_a_bound",
    "verify_manifest",
    "StageAProtocolError", "run_stage_a",
]
