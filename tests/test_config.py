"""Unit tests for the YAML-based config loader."""

from __future__ import annotations

from src.common.config import load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg.project.name == "droneshield-ai"


def test_nested_access_returns_config_wrapper():
    cfg = load_config()
    assert cfg.fusion.weights.alpha_rf == 0.35
    assert cfg.fusion.weights.beta_acoustic == 0.25
    assert cfg.fusion.weights.gamma_visual == 0.30
    assert cfg.fusion.weights.delta_context == 0.10


def test_alert_thresholds_present():
    cfg = load_config()
    thresholds = cfg.alert.thresholds
    assert thresholds.baseline_max < thresholds.elevated_max < thresholds.high_max < thresholds.critical_max


def test_works_regardless_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert cfg.project.name == "droneshield-ai"
