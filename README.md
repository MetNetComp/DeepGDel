# DeepGDel

**[Download Python (.whl)](https://github.com/MetNetComp/DeepGDel/releases/download/v0.3.1/deepgdel-0.3.1-py3-none-any.whl)** · [v0.3.1 release notes](https://github.com/MetNetComp/DeepGDel/releases/tag/v0.3.1)

DeepGDel uses deep learning to predict candidate gene deletion strategies for growth-coupled production of a target metabolite in genome-scale metabolic models. Use one of three pretrained models or train a model on your own protein sequences, SMILES and gene labels.

[Paper · IEEE TCBB 2025](https://doi.org/10.1109/TCBBIO.2025.3590141) · [Python installation](#python) · [Quick start](#quick-start) · [Your own data](#use-your-own-data) · [Outputs](#read-the-results) · [Python API](#python-api)

## How DeepGDel works

![Protein and metabolite sequence encoders joined by a pairwise classifier](docs/figures/overview.png)

Gene-M encodes amino acid sequences and Meta-M encodes SMILES. Each LSTM encoder averages normalized hidden states over the non-padding positions. A classifier combines the two vectors by elementwise multiplication and returns a retention score. During training, two decoders also reconstruct the original sequences.

## Installation

### Python

Use Python 3.10 or later in a virtual environment. From the directory containing the wheel, run

```bash
python -m pip install ./deepgdel-0.3.1-py3-none-any.whl
```

To install from a source checkout, run `python -m pip install .` in the repository root. DeepGDel uses PyTorch 2.6 or later. CPU inference is the default. With a CUDA-enabled PyTorch installation, add `--device cuda` to a prediction or training command.

## Quick start

List the bundled datasets and predict gene retention for succinate using the E. coli core model.

```bash
deepgdel datasets
deepgdel predict --dataset e_coli_core --target succ_e --output runs/succinate
```

Omit `--target` to score all metabolites. Choose a new output directory for each run. The models and data are included in the package and work offline.

| Dataset | Genes | Metabolites |
| --- | ---: | ---: |
| e_coli_core | 137 | 41 |
| iMM904 | 905 | 105 |
| iML1515 | 1,516 | 443 |

## Use your own data

From a source checkout, try the [three-gene example](examples/toy/).

```bash
deepgdel validate --data-dir examples/toy
deepgdel train --data-dir examples/toy --epochs 2 --output runs/fit
deepgdel predict --model runs/fit/model.pt --data-dir examples/toy --output runs/toy
```

Replace the example directory with your own UTF-8 tables. For prediction, supply the gene and metabolite files and choose a compatible checkpoint. See the [input and training guide](docs/custom-data.md).

| File | CSV header | Required for |
| --- | --- | --- |
| genes.csv | `gene,sequence` | Training and prediction |
| metabolites.csv | `metabolite,smiles` | Training and prediction |
| labels.csv | `metabolite,gene,retained` | Training |

## Read the results

Each matrix has one row per metabolite and one column per gene. IDs follow the input tables.

| File | Contents |
| --- | --- |
| `scores.csv` | Retention scores between 0 and 1 |
| `retained.csv` | **1** for retention and **0** for deletion |
| `summary.json` | Model, threshold, device and input dimensions |

A score strictly above 0.5 predicts retention by default. Set `--threshold` to change the cutoff. Use constraint-based metabolic simulations to evaluate growth and product yield for the predicted deletion strategies.

## Python API

```python
from deepgdel import predict

result = predict("e_coli_core", target="succ_e")
for gene, score, retained in zip(
    result["genes"], result["scores"][0], result["retained"][0]
):
    print(gene, round(score, 4), retained)
```

See the [API reference](docs/api.md) for loading data, fitting a model and exporting predictions.

## Repository guide

[Python package](src/deepgdel/) · [Examples](examples/) · [Tests](tests/) · [Contributing](CONTRIBUTING.md)

## License

DeepGDel software is released under the [MIT License](LICENSE). External data and the original figure retain their [source terms](docs/datasets.md).

## Citation

Ziwei Yang and Takeyuki Tamura. [DeepGDel: Deep Learning-Based Gene Deletion Prediction Framework for Growth-Coupled Production in Genome-Scale Metabolic Models](https://doi.org/10.1109/TCBBIO.2025.3590141). IEEE Transactions on Computational Biology and Bioinformatics, 2025.
