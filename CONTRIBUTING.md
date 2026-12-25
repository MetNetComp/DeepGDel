# Contributing

Use Python 3.10 or later. From the repository root, install the package and run the tests.

```bash
python -m pip install -e . pytest build
python -m pytest -q
python -m build
```

Verify the wheel in a fresh environment from outside the source tree. Run the [quick start](README.md#quick-start) and check the output IDs and file names. Keep generated outputs and private data outside the package.
