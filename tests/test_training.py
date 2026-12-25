"""Test sampling, training and checkpoint export."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from deepgdel import load_directory, load_model, train
from deepgdel.paired import PairedModel
from deepgdel.sampling import balanced, eligible, orders


def test_cutoff_and_balancing():
    y = np.zeros((20, 7), dtype=np.uint8)
    y[:1, 0] = 1
    y[:19, 1] = 1
    y[:, 2] = 1
    y[:10, 3] = 1
    panel = eligible(y)
    assert panel.tolist() == [True, True, False, True, False, False, False]
    first = balanced(y, 12, False)
    fixed = balanced(y, 12, True)
    assert first[:, ~panel].all()
    np.testing.assert_array_equal(first[:, panel], fixed[:, panel])
    assert fixed.sum() == 2 * y[fixed].sum()
    with pytest.raises(ValueError, match="both"):
        balanced(y[:, 4:], 12, True)
    for b in (1, 8, 128):
        for order in orders(fixed, panel, 4, 3, b):
            indices = np.ravel_multi_index(order.numpy().T, y.shape)
            np.testing.assert_array_equal(np.sort(indices), np.flatnonzero(fixed))


def test_gradient_and_padding():
    model = PairedModel({"genes": {"tokens": "AC"}, "metabolites": {"tokens": "CO"}})
    x = torch.tensor([[1, 2], [1, 0]])
    padded = torch.nn.functional.pad(x, (0, 2))
    torch.testing.assert_close(model.g.encode(x), model.g.encode(padded))
    loss = model(x, x, torch.tensor([1.0, 0.0]))
    loss.backward()
    for block in (
        model.g.encoder,
        model.g.decoder,
        model.m.encoder,
        model.m.decoder,
        model.head,
    ):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in block.parameters()
        )


def test_training_outputs(tmp_path):
    data = load_directory(Path(__file__).parents[1] / "examples/toy")
    out = tmp_path / "fit"
    checkpoint = train(data, out, epochs=2)
    model, _ = load_model(checkpoint)
    assert isinstance(model, PairedModel)
    settings = json.loads((out / "config.json").read_text())
    assert settings["training_targets"] == list(data.metabolites)
    assert settings["epochs"] == 2
    assert len((out / "history.csv").read_text().splitlines()) == 3
