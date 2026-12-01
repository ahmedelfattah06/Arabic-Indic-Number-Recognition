from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.custom_cnn import CustomCNN
from src.models.model_factory import build_model, load_model_from_checkpoint, save_checkpoint
from src.models.resnet_wrapper import ResNet18DigitClassifier


def test_custom_cnn_shape_and_classes() -> None:
    model = CustomCNN()
    logits = model(torch.rand(4, 1, 28, 28))
    assert logits.shape == (4, 10)
    assert model.count_parameters() > 50_000


def test_custom_cnn_rejects_wrong_channels() -> None:
    model = CustomCNN()
    with pytest.raises(ValueError):
        model(torch.rand(2, 3, 28, 28))


def test_resnet_adapter_and_output() -> None:
    model = ResNet18DigitClassifier(pretrained=False, input_size=64)
    logits = model(torch.rand(2, 1, 28, 28))
    assert logits.shape == (2, 10)
    assert model.pixel_mean.shape == (1, 3, 1, 1)


def test_resnet_freeze_controls() -> None:
    model = ResNet18DigitClassifier(pretrained=False, input_size=64)
    model.freeze_backbone()
    assert model.backbone.fc.weight.requires_grad
    assert not model.backbone.layer1[0].conv1.weight.requires_grad
    model.unfreeze_layer4()
    assert model.backbone.layer4[0].conv1.weight.requires_grad
    assert not model.backbone.layer1[0].conv1.weight.requires_grad
    assert model.count_parameters() > 8_000_000


def test_model_factory_validation() -> None:
    assert isinstance(build_model("custom_cnn"), CustomCNN)
    with pytest.raises(ValueError):
        build_model("unknown")


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    model = CustomCNN(dropout=0.2)
    model.eval()
    sample = torch.rand(1, 1, 28, 28)
    expected = model(sample).detach()
    path = tmp_path / "model.pth"
    save_checkpoint(
        path,
        model,
        model_name="custom_cnn",
        model_config=model.model_config(),
        metrics={"val_accuracy": 0.99},
        epoch=3,
    )
    loaded, metadata = load_model_from_checkpoint(path, device="cpu")
    assert metadata["model_name"] == "custom_cnn"
    assert metadata["metrics"]["val_accuracy"] == 0.99
    assert torch.allclose(expected, loaded(sample), atol=1e-6)


def test_checkpoint_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model_from_checkpoint(tmp_path / "missing.pth")
