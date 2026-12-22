"""Small MotifLab demonstration for the bioinformatics course.

Run `python main.py` to compare the algorithms on the same validation group.
Use `python main.py --method M6 --tf CTCF` to try a single method.
"""

import argparse
from pathlib import Path

import pandas as pd

from src.config import TRAINING_TF_PROFILES
from src.discovery import discover_motif
from src.jaspar_loader import load_jaspar_profile
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT
from src.models.transformer import load_transformer_checkpoint

ROOT = Path(__file__).resolve().parent
PROFILES = TRAINING_TF_PROFILES
METHODS = ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]


def main():
    parser = argparse.ArgumentParser(description="MotifLab DNA motif discovery demo")
    parser.add_argument("--tf", choices=PROFILES, default="MAX")
    parser.add_argument("--method", choices=METHODS + ["all"], default="all")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--beta", type=float, default=1.0, help="M6/M7 neural prior weight; use 0 for M6a")
    args = parser.parse_args()
    if not 2 <= args.count <= 120:
        parser.error("--count must be between 2 and 120")

    if args.beta < 0:
        parser.error("--beta must be non-negative")

    # All methods see the same example DNA sequences from the validation split.
    dataset = pd.read_csv(ROOT / "data/synthetic/synthetic_dataset_val.csv")
    positive_sequences = dataset[dataset.Is_Positive]
    group = positive_sequences[positive_sequences.TF_Name == args.tf].head(args.count)
    profile = load_jaspar_profile(ROOT / "data/jaspar" / f"{PROFILES[args.tf]}.jaspar")
    width = profile.ppm.shape[1]
    methods = METHODS if args.method == "all" else [args.method]
    model = None
    if any(method in {"M5", "M6", "M7"} for method in methods):
        model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT)

    print(f"MotifLab demo | {args.tf} | {len(group)} sequences | motif width {width}\n")
    for method in methods:
        result = discover_motif(
            method, group.Sequence.tolist(), width,
            sequence_ids=group.Sequence_ID.tolist(), reference_profile=profile,
            model=model, iterations=5 * len(group), restarts=3, beta=args.beta,
        )
        starts = [pred["Predicted_Start"] for pred in result["predictions"]]
        correct_starts = sum(
            predicted == actual
            for predicted, actual in zip(starts, group.Motif_Start)
        )
        exact = correct_starts / len(group)
        print(f"{method}: consensus={result.get('Consensus_Motif', 'N/A'):21s}  "
              f"exact start={exact:6.1%}  runtime={result['Runtime']:.3f}s")
    print("\nSmall validation demo. Full experiment results are in results/.")


if __name__ == "__main__":
    main()
