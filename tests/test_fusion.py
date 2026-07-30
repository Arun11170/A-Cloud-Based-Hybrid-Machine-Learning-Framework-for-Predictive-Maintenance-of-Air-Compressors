"""Unit tests for training/fusion.py."""

from __future__ import annotations

import numpy as np
import pytest

from training.adapters.eilof_adapter import EILOFResult
from training.adapters.kan_ad_adapter import KANADResult
from training.fusion import AlignmentError, FusionResult, HybridFusionEngine, InvalidThresholdError


@pytest.fixture
def sample_model_results():
    timestamps = np.array(["2026-07-29T10:00:00Z", "2026-07-29T10:00:01Z", "2026-07-29T10:00:02Z"])
    indices = np.array([0, 1, 2])

    eilof_res = EILOFResult(
        scores=np.array([1.0, 2.0, 3.5], dtype=np.float32),
        labels=np.array([0, 1, 1], dtype=np.int8),
        timestamps=timestamps,
        window_indices=indices,
    )

    kan_res = KANADResult(
        vibration_scores=np.array([0.1, 0.5, 1.2], dtype=np.float32),
        temperature_scores=np.array([0.05, 0.4, 1.0], dtype=np.float32),
        combined_score=np.array([0.075, 0.45, 1.1], dtype=np.float32),
        labels=np.array([0, 0, 1], dtype=np.int8),
        timestamps=timestamps,
        window_indices=indices,
    )
    return eilof_res, kan_res


def test_hybrid_fusion_execution(sample_model_results):
    eilof_res, kan_res = sample_model_results
    engine = HybridFusionEngine(
        alpha=0.5,
        beta=0.5,
        gamma=0.5,
        delta=0.5,
        warning_threshold=1.5,
        critical_threshold=2.0,
    )

    res: FusionResult = engine.fuse(eilof_res, kan_res)

    assert isinstance(res, FusionResult)
    assert len(res.hybrid_scores) == 3
    # Window 0: gamma*1.0 + delta*(0.5*0.1 + 0.5*0.05) = 0.5*1.0 + 0.5*0.075 = 0.5375 -> HEALTHY
    assert res.health_status[0] == "HEALTHY"
    # Window 2: gamma*3.5 + delta*(0.5*1.2 + 0.5*1.0) = 0.5*3.5 + 0.5*1.1 = 2.3 -> CRITICAL
    assert res.health_status[2] == "CRITICAL"


def test_fusion_invalid_thresholds():
    with pytest.raises(InvalidThresholdError):
        HybridFusionEngine(warning_threshold=2.5, critical_threshold=1.5)


def test_fusion_alignment_mismatch(sample_model_results):
    eilof_res, kan_res = sample_model_results
    # Create length mismatch
    bad_eilof = EILOFResult(
        scores=np.array([1.0, 2.0]),
        labels=np.array([0, 1]),
        timestamps=np.array(["t1", "t2"]),
        window_indices=np.array([0, 1]),
    )
    engine = HybridFusionEngine()
    with pytest.raises(AlignmentError):
        engine.fuse(bad_eilof, kan_res)
