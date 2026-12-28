from secondbrain.verification.confidence import (
    compute_confidence, decide, label_for, strip_verbal_confidence,
)


import pytest


def test_srs_formula():
    # C = 0.4*s_top + 0.3*r + 0.3*g with s_top = 0.8, r = 2/4, g = 0.9
    assert compute_confidence([0.8, 0.7, 0.6, 0.5], 0.9, relevant=2) == pytest.approx(0.32 + 0.15 + 0.27)


def test_missing_inputs():
    assert compute_confidence([0.8, 0.6], None, relevant=2) == pytest.approx((0.32 + 0.3) / 0.7, abs=1e-3)
    assert compute_confidence([0.8, 0.4], 1.0) == pytest.approx(0.32 + 0.15 + 0.3)  # r from the similarity cut-off
    assert compute_confidence([], None) == 0.0


def test_labels():
    assert [label_for(x) for x in (0.8, 0.6, 0.59)] == ["High", "Medium", "Low"]


def test_decide_paths():
    assert decide(True, 0.6, 0) == "deliver"
    assert decide(None, 0.6, 0) == "deliver"
    assert decide(True, 0.59, 0) == "retry"
    assert decide(True, 0.59, 1) == "abstain"
    assert decide(False, 0.9, 1) == "abstain"


def test_strip_verbal_confidence():
    assert strip_verbal_confidence("Answer text\n\nConfidence:\nHigh") == "Answer text"
    assert strip_verbal_confidence("Answer text\n**Confidence:** Medium") == "Answer text"
    assert strip_verbal_confidence("No marker here") == "No marker here"
