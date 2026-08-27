from pathlib import Path

import pytest

from unified_mtl.config import ExperimentConfig, load_config


def test_paper_defaults_are_valid():
    cfg = ExperimentConfig()
    cfg.validate()
    assert cfg.model.backbone == "densenet201"
    assert cfg.model.embed_dim == 712
    assert cfg.model.encoder_layers == 8
    assert cfg.model.decoder_layers == 8
    assert cfg.model.self_attention_heads == 4
    assert cfg.model.cross_attention_heads == 1
    assert cfg.training.learning_rate == pytest.approx(3e-5)
    assert cfg.training.weight_decay == pytest.approx(1e-4)


def test_repository_paper_yaml_loads():
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "paper.yaml")
    assert cfg.model.vocab_size == 10_000
    assert cfg.model.sequence_length == 100
    assert cfg.training.epochs == 50


def test_invalid_attention_divisibility_is_rejected():
    cfg = ExperimentConfig()
    cfg.model.embed_dim = 711
    with pytest.raises(ValueError):
        cfg.validate()
