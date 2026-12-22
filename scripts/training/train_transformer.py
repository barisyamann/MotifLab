"""Train the final Transformer using the original training configuration."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import get_device
from src.torch_dataset import MotifSequenceDataset
from src.training import train_transformer


def main():
    parser = argparse.ArgumentParser(description="Train MotifLab Transformer")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    config_path = ROOT / "results/transformer_v6_v10/M5_V10_D3_BIO/training_config.json"
    config = json.loads(config_path.read_text())
    settings = config["training_config"]
    device = get_device(args.device)
    settings.update(max_epochs=args.epochs, num_workers=0, use_amp=device.type == "cuda")

    train = MotifSequenceDataset(
        ROOT / "data/synthetic_scaled/D3_BIO_train.csv",
        augment_rc=True,
        rc_prob=settings["rc_augment_prob"],
        seed=settings["seed"],
    )
    validation = MotifSequenceDataset(ROOT / "data/synthetic/synthetic_dataset_val.csv")
    train_transformer(
        train, validation, config["model_config"], settings, device,
        checkpoint_path=ROOT / "checkpoints/retrained/transformer_best.pt",
        results_dir=ROOT / "results/retrained",
    )


if __name__ == "__main__":
    main()
