"""Tests for the Monte Carlo fusion estimator's machinery.

These verify the SAMPLER and the METRICS -- that the copula reproduces the
requested marginals and correlation, and that the scoring code is right. They
say nothing about whether fusion helps in reality; that depends on a
correlation structure no one has measured. See docs/phase4_fusion.md.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fusion_monte_carlo.py"
spec = importlib.util.spec_from_file_location("fusion_monte_carlo", SCRIPT)
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


# --- copula sampler -----------------------------------------------------


def test_uniforms_are_uniform():
    u = mc.gaussian_copula_uniforms(20000, 3, 0.0, np.random.default_rng(0))
    assert u.shape == (20000, 3)
    assert 0.0 <= u.min() and u.max() <= 1.0
    assert u.mean() == pytest.approx(0.5, abs=0.02)


def test_rho_zero_gives_near_independent_columns():
    u = mc.gaussian_copula_uniforms(20000, 3, 0.0, np.random.default_rng(1))
    assert abs(np.corrcoef(u[:, 0], u[:, 1])[0, 1]) < 0.05


def test_higher_rho_gives_higher_correlation():
    rng = np.random.default_rng(2)
    low = mc.gaussian_copula_uniforms(20000, 3, 0.2, rng)
    high = mc.gaussian_copula_uniforms(20000, 3, 0.8, rng)
    assert (np.corrcoef(high[:, 0], high[:, 1])[0, 1]
            > np.corrcoef(low[:, 0], low[:, 1])[0, 1])


def test_rho_correlation_is_approximately_recovered():
    """Gaussian copula: Pearson correlation of the uniforms tracks rho."""
    u = mc.gaussian_copula_uniforms(40000, 3, 0.6, np.random.default_rng(3))
    assert np.corrcoef(u[:, 0], u[:, 1])[0, 1] == pytest.approx(0.6, abs=0.05)


def test_invalid_rho_rejected():
    with pytest.raises(ValueError):
        mc.gaussian_copula_uniforms(10, 3, 1.0, np.random.default_rng(0))


# --- empirical inverse CDF ----------------------------------------------


def test_quantile_reproduces_the_source_marginal():
    """The point of the copula: marginals stay exactly as measured."""
    rng = np.random.default_rng(4)
    source = rng.beta(2.0, 5.0, size=5000)
    drawn = mc.empirical_quantile(source, rng.random(20000))
    assert drawn.mean() == pytest.approx(source.mean(), abs=0.02)
    assert np.median(drawn) == pytest.approx(np.median(source), abs=0.02)


def test_quantile_respects_source_bounds():
    source = np.array([0.2, 0.4, 0.6])
    drawn = mc.empirical_quantile(source, np.linspace(0, 1, 50))
    assert drawn.min() >= 0.2 and drawn.max() <= 0.6


def test_empty_distribution_raises():
    with pytest.raises(ValueError):
        mc.empirical_quantile(np.array([]), np.array([0.5]))


# --- metrics ------------------------------------------------------------


def test_perfect_separation_gives_auc_one():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    truth = np.array([0, 0, 1, 1])
    assert mc.roc_auc(scores, truth) == pytest.approx(1.0)


def test_inverted_separation_gives_auc_zero():
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    truth = np.array([0, 0, 1, 1])
    assert mc.roc_auc(scores, truth) == pytest.approx(0.0)


def test_all_ties_give_auc_half():
    scores = np.full(100, 0.5)
    truth = np.array([0, 1] * 50)
    assert mc.roc_auc(scores, truth) == pytest.approx(0.5)


def test_auc_is_nan_without_both_classes():
    assert np.isnan(mc.roc_auc(np.array([0.5, 0.6]), np.array([1, 1])))


def test_best_threshold_finds_perfect_split():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    truth = np.array([0, 0, 1, 1])
    best = mc.best_threshold_metrics(scores, truth, np.linspace(0, 1, 101))
    assert best["f1"] == pytest.approx(1.0)
    assert best["fp"] == 0 and best["fn"] == 0


def test_best_threshold_reports_a_consistent_confusion_matrix():
    rng = np.random.default_rng(5)
    scores, truth = rng.random(200), (rng.random(200) < 0.5).astype(int)
    best = mc.best_threshold_metrics(scores, truth, np.linspace(0, 1, 51))
    assert best["tp"] + best["fp"] + best["fn"] + best["tn"] == 200


# --- the assumed visual negatives --------------------------------------


def test_visual_negative_assumptions_are_ordered_by_pessimism():
    """optimistic < moderate < pessimistic in mean false-positive score."""
    rng = np.random.default_rng(6)
    means = [mc.synthetic_visual_negatives(a, 20000, rng).mean()
             for a in ("optimistic", "moderate", "pessimistic")]
    assert means[0] < means[1] < means[2]


def test_visual_negative_samples_stay_in_unit_range():
    rng = np.random.default_rng(7)
    for assumption in ("optimistic", "moderate", "pessimistic"):
        values = mc.synthetic_visual_negatives(assumption, 1000, rng)
        assert values.min() >= 0.0 and values.max() <= 1.0


def test_unknown_visual_assumption_rejected():
    with pytest.raises(ValueError):
        mc.synthetic_visual_negatives("wishful", 10, np.random.default_rng(0))


# --- end-to-end sampling behaviour --------------------------------------


def _distributions() -> dict:
    """Tiny stand-in with clearly separated classes."""
    rng = np.random.default_rng(8)
    out = {}
    for name in mc.MODALITIES:
        out[name] = {"samples": {
            "drone_present": list(np.clip(rng.normal(0.8, 0.1, 400), 0, 1)),
            "no_drone": list(np.clip(rng.normal(0.2, 0.1, 400), 0, 1)),
        }}
    return out


def test_simulation_runs_and_reports_a_gain_field():
    from src.fusion.context import NullContext
    from src.fusion.engine import FusionEngine

    result = mc.simulate(_distributions(), 0.0, 300, 0.5,
                         FusionEngine(context_provider=NullContext()),
                         np.random.default_rng(9), "moderate")
    assert set(result["per_modality"]) == set(mc.MODALITIES)
    assert "fusion_f1_gain_over_best_single" in result
    assert 0.0 <= result["fused"]["f1"] <= 1.0


def test_independent_errors_favour_fusion_more_than_correlated_ones():
    """The central qualitative claim -- and the reason rho must be swept.

    With identical marginals, fusion's advantage should shrink as errors
    become correlated. If this ever fails, the headline framing is wrong.
    """
    from src.fusion.context import NullContext
    from src.fusion.engine import FusionEngine

    engine = FusionEngine(context_provider=NullContext())
    distributions = _distributions()
    independent = mc.simulate(distributions, 0.0, 4000, 0.5, engine,
                              np.random.default_rng(10), "moderate")
    correlated = mc.simulate(distributions, 0.9, 4000, 0.5, engine,
                             np.random.default_rng(10), "moderate")
    assert (independent["fusion_auc_gain_over_best_single"]
            >= correlated["fusion_auc_gain_over_best_single"])
