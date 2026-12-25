# Input and training guide

Use the three CSV headers in [examples/toy](../examples/toy/). ID matching is case sensitive. Use a unique ID for each gene and each metabolite. In the label table, each metabolite–gene pair must be unique. Row order may differ between tables. Supply a complete matrix of 0 and 1 labels for training. Prediction requires only `genes.csv` and `metabolites.csv`.

Use one-letter amino acid codes and valid, case-sensitive SMILES strings. Both fields use printable ASCII characters without whitespace. For prediction, use characters from the checkpoint’s protein and SMILES vocabularies. Padding is on the right and excluded from pooling and reconstruction loss.

## Training

Use `deepgdel train --data-dir my_data --epochs 10 --output runs/fit`. The command fits all supplied rows. Prepare a separate test directory before training if estimating performance. A model may see the same protein in many pairs. Split by target to assess generalization to other metabolites.

Each batch contains target–gene pairs. The fixed training mask first balances each mixed gene, then balances the two states globally. Include both label values (0 and 1) in the training data. Training uses Adam at 0.001, 100 epochs, eight pairs per batch and seed 1001 by default. Use `--epochs 2` for an interface check.

The output contains model.pt with encoder, decoder and classifier weights and vocabularies, history.csv with training loss and config.json with training settings and target IDs. Load only trusted checkpoints. Use a paired model checkpoint in the `deepgdel-id-v2` format.
