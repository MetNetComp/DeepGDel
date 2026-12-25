"""Reusable prediction, export and training interfaces."""

import csv
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch

from .dataio import DATASETS, ROOT, Dataset, load_dataset
from .network import encode, vocabulary
from .paired import PairedModel
from .sampling import balanced, eligible, orders


def specs(data):
    return {
        "genes": vocabulary(data.genes.values()),
        "metabolites": vocabulary(data.metabolites.values()),
    }


def device_name(device):
    if device not in ("cpu", "cuda") or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("Choose cpu or an available CUDA device")
    return device


def load_model(source, device="cpu"):
    """Return an inference network and its token maps."""
    if source in DATASETS:
        source = ROOT / source / "model.pt"
    ckpt = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("format") != "deepgdel-id-v2":
        raise ValueError("Expected a paired checkpoint from deepgdel train")
    spec, state = ckpt["spec"], ckpt["state"]
    model = PairedModel(spec)
    model.load_state_dict(state)
    return model.to(device_name(device)).eval(), spec


@torch.inference_mode()
def embeddings(model, spec, data, batch_size=32):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    device = next(model.parameters()).device

    def branch(net, values, key):
        tokens = encode(values, spec[key])
        return torch.cat(
            [net(part.to(device)).cpu() for part in tokens.split(batch_size)]
        )

    return branch(model.g.encode, data.genes.values(), "genes"), branch(
        model.m.encode, data.metabolites.values(), "metabolites"
    )


def write_table(path, columns, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def new_path(output):
    path = Path(output)
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    return path


def predict(
    source="iMM904",
    *,
    data=None,
    target=None,
    threshold=0.5,
    device="cpu",
    batch_size=32,
    output=None,
):
    """Predict retained states in input ID order without using labels."""
    path = new_path(output) if output is not None else None
    if data is None:
        data = load_dataset(source)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0,1]")
    if target is not None and target not in data.metabolites:
        raise ValueError(f"Unknown target: {target}")
    targets = data.metabolites if target is None else {target: data.metabolites[target]}
    panel = list(data.genes)
    subset = Dataset(data.genes, targets, {})
    net, spec = load_model(source, device)
    with torch.inference_mode():
        genes, mets = embeddings(net, spec, subset, batch_size)
        logits = net.grid(genes, mets)
        scores = torch.sigmoid(logits.double())
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite model output")
        calls = (scores > threshold).int().tolist()
    result = {
        "genes": panel,
        "metabolites": list(targets),
        "scores": scores.tolist(),
        "retained": calls,
    }
    if path is not None:
        path.mkdir(parents=True)
        for key in ("scores", "retained"):
            write_table(
                path / f"{key}.csv",
                ["metabolite", *panel],
                ([t, *row] for t, row in zip(targets, result[key])),
            )
        summary = {
            "model": str(source),
            "format": "deepgdel-id-v2",
            "comparison": ">",
            "genes": len(panel),
            "metabolites": len(targets),
            "threshold": threshold,
            "device": device,
            "torch": str(torch.__version__),
            "target": target,
        }
        (path / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return result


def train(data, output, *, epochs=100, batch_size=8, seed=1001, lr=0.001, device="cpu"):
    """Fit a paired model on the supplied labeled targets."""
    path = new_path(output)
    if not data.labels:
        raise ValueError("Training requires labels.csv")
    if (
        not isinstance(epochs, int)
        or epochs < 1
        or not isinstance(batch_size, int)
        or batch_size < 1
        or not math.isfinite(lr)
        or lr <= 0
        or seed < 0
    ):
        raise ValueError(
            "Use positive epochs, batch size and rate, and a nonnegative seed"
        )
    genes = sorted(data.genes)
    spec = specs(data)
    torch.manual_seed(seed)
    net = PairedModel(spec).to(device_name(device))
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    g = encode([data.genes[i] for i in genes], spec["genes"])
    m = encode(data.metabolites.values(), spec["metabolites"])
    gl, ml = g.ne(0).sum(1), m.ne(0).sum(1)
    g, m = g.to(device), m.to(device)

    y = np.array(
        [[data.labels[t][i] for i in genes] for t in data.metabolites], dtype=np.uint8
    )
    panel = eligible(y)
    mask = balanced(y, 3 * seed, True)
    truth = torch.tensor(y, dtype=torch.float32, device=device)
    history = []
    path.mkdir(parents=True)
    for epoch, order in enumerate(orders(mask, panel, seed, epochs, batch_size), 1):
        net.train()
        total = torch.zeros((), device=device)
        batches = order.split(batch_size)
        for step, batch in enumerate(batches, 1):
            j, i = batch.T
            optimizer.zero_grad(set_to_none=True)
            loss = net(g[i, : gl[i].max()], m[j, : ml[j].max()], truth[j, i])
            loss.backward()
            optimizer.step()
            total += loss.detach()
            if step % 2000 == 0:
                logging.getLogger(__name__).info(
                    "Epoch %d/%d, batch %d/%d", epoch, epochs, step, len(batches)
                )
        if not torch.isfinite(total):
            raise RuntimeError("Nonfinite training loss")
        mean_loss = total.item() / len(batches)
        history.append((epoch, mean_loss))
        logging.getLogger(__name__).info(
            "Epoch %d/%d, mean batch loss %.6f", epoch, epochs, mean_loss
        )
    torch.save(
        {
            "format": "deepgdel-id-v2",
            "spec": spec,
            "state": net.cpu().state_dict(),
        },
        path / "model.pt",
    )
    write_table(path / "history.csv", ["epoch", "mean_batch_loss"], history)
    settings = {
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "lr": lr,
        "device": device,
        "pairs": int(mask.sum()),
        "torch": str(torch.__version__),
        "training_targets": list(data.metabolites),
    }
    (path / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    return path / "model.pt"
