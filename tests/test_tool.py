from pathlib import Path

import pytest
import torch

from deepgdel import Dataset, load_dataset, load_directory, load_model, predict, train
from deepgdel.cli import main

TOY = Path(__file__).parents[1] / "examples" / "toy"


@pytest.mark.parametrize(
    "name,n,m", [("e_coli_core", 137, 41), ("iMM904", 905, 105), ("iML1515", 1516, 443)]
)
def test_bundles(name, n, m):
    data = load_dataset(name)
    assert len(data.genes) == n and len(data.labels) == m
    assert set(data.labels) == set(data.metabolites)
    load_model(name)


def test_id_order(tmp_path):
    d = load_directory(TOY)
    assert d.labels["T1"]["G1"] == 1 and d.labels["T1"]["G2"] == 0
    p = train(d, tmp_path / "first")
    labels = {t: dict(reversed(list(v.items()))) for t, v in d.labels.items()}
    q = train(Dataset(d.genes, d.metabolites, labels), tmp_path / "other")
    a = predict(p, data=d)
    assert predict(q, data=d)["scores"] == a["scores"]
    reverse = Dataset(dict(reversed(list(d.genes.items()))), d.metabolites, {})
    b = predict(p, data=reverse)
    assert a["genes"] == b["genes"][::-1]
    for u, v in zip(a["scores"], b["scores"]):
        assert u == pytest.approx(v[::-1], abs=1e-6)
    assert predict(p, data=d, target="T1")["scores"][0] == pytest.approx(
        a["scores"][0], abs=1e-6
    )
    with pytest.raises(ValueError):
        predict(p, data=d, target="bad")
    with pytest.raises(ValueError):
        predict(p, data=d, threshold=float("nan"))
    with pytest.raises(ValueError):
        train(reverse, tmp_path / "bad")
    with pytest.raises(FileExistsError):
        predict(p, data=d, output=tmp_path / "first")


def test_invalid(tmp_path):
    d = load_directory(TOY)
    del d.labels["T1"]["G2"]
    with pytest.raises(ValueError):
        Dataset(d.genes, d.metabolites, d.labels)
    (tmp_path / "genes.csv").write_text("gene,sequence\nA,MA\nA,MT\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_directory(tmp_path)
    torch.save({"state": {}}, tmp_path / "unknown.pt")
    with pytest.raises(ValueError):
        load_model(tmp_path / "unknown.pt")


def test_cli(tmp_path):
    args = [
        "predict",
        "--dataset",
        "e_coli_core",
        "--target",
        "succ_e",
        "--output",
        str(tmp_path / "core"),
    ]
    assert main(args) == 0
    assert main(args) == 2
    assert (tmp_path / "core" / "summary.json").exists()
    assert main(["validate", "--data-dir", str(TOY)]) == 0
    assert main(["datasets"]) == 0
