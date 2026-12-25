# Python API

Import from `deepgdel`. See [the runnable script](../examples/run.py).

| Call | Result |
| --- | --- |
| `load_dataset(name)` | A Dataset with gene, metabolite and label dictionaries |
| `load_directory(path)` | The same representation from custom CSVs |
| `train(data, output, epochs=100, batch_size=8, seed=1001, lr=0.001, device="cpu")` | Path to a new model.pt |
| `load_model(source, device="cpu")` | Evaluation-mode network and token specifications |
| `predict(source="iMM904", data=None, target=None, threshold=0.5, device="cpu", batch_size=32, output=None)` | Dictionary containing genes, metabolites, scores and retained |

Pass optional arguments by keyword. Use a dataset name or a trusted model.pt path for source. Provide data for a custom checkpoint. Both matrices have shape (number of targets, number of genes). Labels are unused in prediction.

```python
from deepgdel import load_directory, train, predict
data = load_directory("examples/toy")
model = train(data, "runs/api-fit", epochs=2)
result = predict(model, data=data, target="T1", output="runs/api-test")
```
