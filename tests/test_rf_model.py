"""RF spectrogram CNN (src/rf/model.py)."""

from __future__ import annotations

import pytest
import torch

from src.common.config import load_config
from src.rf.model import RFSpectrogramCNN, build_model


def make_batch(batch=4, freq=129, frames=128):
    return torch.randn(batch, 2, freq, frames)


def test_forward_maps_batch_to_class_logits():
    model = RFSpectrogramCNN(num_classes=4)
    out = model(make_batch(batch=3))
    assert out.shape == (3, 4)
    assert torch.isfinite(out).all()


def test_build_model_uses_config_hyperparameters():
    cfg = load_config()
    model = build_model(cfg, num_classes=4)
    assert model.conv_filters == list(cfg.rf.model.conv_filters)
    assert model.kernel_size == cfg.rf.model.kernel_size
    assert model.dropout_p == cfg.rf.model.dropout


def test_global_pooling_tolerates_different_frame_counts():
    """Changing the STFT frame count must not break the classifier head."""
    model = RFSpectrogramCNN(num_classes=3).eval()
    with torch.inference_mode():
        assert model(make_batch(batch=2, frames=128)).shape == (2, 3)
        assert model(make_batch(batch=2, frames=64)).shape == (2, 3)


def test_hyperparameters_round_trip_through_a_checkpoint(tmp_path):
    model = RFSpectrogramCNN(num_classes=5, conv_filters=(8, 16), kernel_size=5, dropout=0.1)
    path = tmp_path / "ckpt.pt"
    torch.save({"state_dict": model.state_dict(), "hyperparameters": model.hyperparameters()}, path)

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    restored = RFSpectrogramCNN(**ckpt["hyperparameters"])
    restored.load_state_dict(ckpt["state_dict"])

    model.eval()
    restored.eval()
    batch = make_batch(batch=2)
    with torch.inference_mode():
        assert torch.allclose(model(batch), restored(batch))


def test_model_stays_small_enough_for_a_cpu_target():
    """Guard against silently growing past what the CPU-only target allows."""
    model = build_model(load_config(), num_classes=10)
    assert model.num_parameters() < 500_000


def test_dropout_is_active_in_train_mode_only():
    model = RFSpectrogramCNN(num_classes=4, dropout=0.9)
    batch = make_batch(batch=8)

    model.eval()
    with torch.inference_mode():
        assert torch.allclose(model(batch), model(batch))

    model.train()
    torch.manual_seed(0)
    first = model(batch)
    torch.manual_seed(1)
    assert not torch.allclose(first, model(batch))


def test_rejects_unbatched_input():
    model = RFSpectrogramCNN(num_classes=3)
    with pytest.raises(ValueError, match=r"\(B, C, F, T\)"):
        model(torch.randn(2, 129, 128))


def test_rejects_degenerate_configuration():
    with pytest.raises(ValueError, match="num_classes"):
        RFSpectrogramCNN(num_classes=1)
    with pytest.raises(ValueError, match="conv_filters"):
        RFSpectrogramCNN(num_classes=3, conv_filters=())


def test_model_can_overfit_a_tiny_batch():
    """Sanity check that gradients flow and the head can learn at all."""
    torch.manual_seed(0)
    model = RFSpectrogramCNN(num_classes=2, conv_filters=(8, 16), dropout=0.0)
    batch = torch.randn(6, 2, 33, 16)
    targets = torch.tensor([0, 0, 0, 1, 1, 1])
    batch[targets == 1] += 3.0  # make the classes trivially separable

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    first_loss = None
    for _ in range(60):
        optimizer.zero_grad()
        loss = criterion(model(batch), targets)
        loss.backward()
        optimizer.step()
        if first_loss is None:
            first_loss = float(loss.detach())

    model.eval()
    with torch.inference_mode():
        assert (model(batch).argmax(dim=-1) == targets).all()
    assert float(loss.detach()) < first_loss
