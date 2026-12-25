"""Run the synthetic example from any working directory."""

import argparse
from pathlib import Path

from deepgdel import load_directory, predict, train

p = argparse.ArgumentParser()
p.add_argument("--output", required=True, type=Path)
folder = p.parse_args().output
folder.mkdir(parents=True)
data = load_directory(Path(__file__).with_name("toy"))
model = train(data, folder / "training", epochs=2)
print(predict(model, data=data, output=folder / "predictions")["retained"])
