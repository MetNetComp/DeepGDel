"""Strict ID-based tables and readers for the original DeepGDel archives."""

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).parent / "data"
DATASETS = ("e_coli_core", "iMM904", "iML1515")


def table(text, columns):
    rows = csv.reader(io.StringIO(text), strict=True)
    if next(rows, None) != list(columns):
        raise ValueError("Expected header: " + ",".join(columns))
    for row in rows:
        if len(row) != len(columns) or any(not v or v != v.strip() for v in row):
            raise ValueError(f"Invalid row {rows.line_num} in {columns[0]} table")
        yield row


def unique(rows):
    result = {}
    for key, value in rows:
        if key in result:
            raise ValueError(f"Duplicate ID: {key}")
        if any(c.isspace() for c in value) or not value.isascii():
            raise ValueError(f"Invalid sequence for {key}")
        result[key] = value
    if not result:
        raise ValueError("Empty input table")
    return result


def read_pairs(path, columns):
    return unique(table(Path(path).read_text(encoding="utf-8-sig"), columns))


def archive(path, columns):
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if name.endswith(".csv") and not name.startswith((".", "__MACOSX/")):
                yield Path(name).stem, table(z.read(name).decode("utf-8-sig"), columns)


@dataclass
class Dataset:
    genes: dict
    metabolites: dict
    labels: dict

    def __post_init__(self):
        if not self.genes or not self.metabolites:
            raise ValueError("Empty dataset")
        if self.labels and set(self.labels) != set(self.metabolites):
            raise ValueError("Label and metabolite IDs differ")
        for target, row in self.labels.items():
            if set(row) != set(self.genes) or not set(row.values()) <= {0, 1}:
                raise ValueError(f"{target}: expected one binary label per gene")

    def variable_genes(self):
        if not self.labels:
            raise ValueError("Labels required for the variable panel")
        n = len(self.labels)
        return [
            g
            for g in self.genes
            if n <= 20 * sum(r[g] for r in self.labels.values()) <= 19 * n
        ]


def binary(rows):
    result = unique(rows)
    if not set(result.values()) <= {"0", "1"}:
        raise ValueError("Expected retained values 0 or 1")
    return {g: int(v) for g, v in result.items()}


def load_dataset(name):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")
    p = ROOT / name
    genes = unique(
        pair
        for _, rows in archive(p / "genes.zip", ("Gene", "AA Sequence"))
        for pair in rows
    )
    targets = read_pairs(p / "metabolites.csv", ("Metabolite", "Smiles"))
    labels = {
        t: binary(rows) for t, rows in archive(p / "labels.zip", ("Gene", "Deleted"))
    }
    return Dataset(genes, targets, labels)


def load_directory(folder):
    p = Path(folder)
    genes = read_pairs(p / "genes.csv", ("gene", "sequence"))
    targets = read_pairs(p / "metabolites.csv", ("metabolite", "smiles"))
    labels = {}
    if (p / "labels.csv").exists():
        rows = table(
            (p / "labels.csv").read_text(encoding="utf-8-sig"),
            ("metabolite", "gene", "retained"),
        )
        for target, g, v in rows:
            row = labels.setdefault(target, {})
            if g in row or v not in ("0", "1"):
                raise ValueError("Duplicate or invalid label")
            row[g] = int(v)
        if not labels:
            raise ValueError("Empty labels.csv")
    return Dataset(genes, targets, labels)
