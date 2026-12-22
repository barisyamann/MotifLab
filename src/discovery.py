"""One entry point for the seven motif discovery methods.

The actual algorithms live in classical/, models/ and hybrid/. This file
connects them to the command-line demo and the Streamlit application.
"""

import time

from src.classical.em import expectation_maximization
from src.classical.gibbs import gibbs_sampling
from src.classical.kmer import run_kmer_analysis
from src.classical.pwm import (
    build_ppm,
    compute_background_probabilities,
    ppm_to_pwm,
    scan_sequence_pwm,
)
from src.dna_utils import validate_sequence
from src.hybrid.adaptive_gibbs import adaptive_transformer_guided_gibbs
from src.hybrid.transformer_guided_gibbs import (
    DEFAULT_M6_CHECKPOINT,
    extract_transformer_priors,
    transformer_guided_gibbs,
)
from src.jaspar_loader import ppm_to_consensus
from src.models.transformer import load_transformer_checkpoint


def discover_motif(
    method, sequences, motif_width, *, sequence_ids=None, reference_profile=None,
    model=None, iterations=300, restarts=2, seed=42, beta=1.0,
    both_strands=False,
):
    """Run M1–M7 and return the predicted positions, motif matrix and scores."""
    method = method.upper()
    if method not in {"M1", "M2", "M3", "M4", "M5", "M6", "M7"}:
        raise ValueError("Select an algorithm from M1 to M7.")
    sequences = [sequence.upper() for sequence in sequences]
    if not sequences or not all(validate_sequence(seq) for seq in sequences):
        raise ValueError("Provide valid DNA sequences (A, C, G, T, N).")
    if not 1 <= motif_width <= min(map(len, sequences)):
        raise ValueError("Every sequence must be at least the motif width long.")
    if method in {"M3", "M4", "M6", "M7"} and len(sequences) < 2:
        raise ValueError("This algorithm requires at least two sequences.")
    if method == "M2" and (reference_profile is None or reference_profile.ppm.shape[1] != motif_width):
        raise ValueError("Reference PWM requires a profile with the selected motif width.")
    if method == "M1" and not any(
        "N" not in seq[i:i + motif_width]
        for seq in sequences for i in range(len(seq) - motif_width + 1)
    ):
        raise ValueError("K-mer discovery requires at least one unambiguous DNA window.")

    ids = list(sequence_ids) if sequence_ids is not None else [
        f"SEQ_{i+1:03d}" for i in range(len(sequences))
    ]
    if len(ids) != len(sequences):
        raise ValueError("Provide one sequence ID per sequence.")
    background = compute_background_probabilities(sequences)
    priors = None
    common = dict(sequence_ids=ids, both_strands=both_strands)

    # M5, M6 and M7 share the same neural predictions.
    if method in {"M5", "M6", "M7"}:
        if model is None:
            model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT)
        priors = extract_transformer_priors(sequences, motif_width, model)

    if method == "M1":
        result = run_kmer_analysis(sequences, k=motif_width, **common)
    elif method == "M2":
        started = time.perf_counter()
        pwm = ppm_to_pwm(reference_profile.ppm, background)
        predictions = []
        for sid, sequence in zip(ids, sequences):
            hit = scan_sequence_pwm(sequence, pwm, scan_reverse_complement=both_strands)
            predictions.append({
                "Sequence_ID": sid,
                "Predicted_Start": int(hit["best_start"]),
                "Predicted_End": int(hit["best_end"]),
                "Predicted_Motif": hit["best_motif"],
                "Strand": hit["best_strand"],
                "Score": round(float(hit["best_score"]), 4),
            })
        result = {
            "PPM": reference_profile.ppm,
            "Consensus_Motif": reference_profile.consensus,
            "Runtime": time.perf_counter() - started,
            "predictions": predictions,
        }
    elif method == "M3":
        result = gibbs_sampling(
            sequences, motif_width, iterations=iterations, restarts=restarts,
            seed=seed, background_probs=background, **common,
        )
    elif method == "M4":
        result = expectation_maximization(
            sequences, motif_width, max_iterations=40, restarts=restarts,
            seed=seed, background_probs=background, **common,
        )
    elif method == "M5":
        predictions = []
        for sid, sequence, start, presence in zip(ids, sequences, priors["top1_starts"], priors["presence_probs"]):
            end = start + motif_width
            predictions.append({
                "Sequence_ID": sid, "Predicted_Start": int(start),
                "Predicted_End": int(end), "Predicted_Motif": sequence[start:end],
                "Strand": "+/- (RC-sym)", "Score": round(float(presence), 4),
            })
        result = {"Runtime": priors["inference_runtime"], "predictions": predictions}
    elif method == "M6":
        result = transformer_guided_gibbs(
            sequences, motif_width, precomputed_priors=priors,
            iterations=iterations, restarts=restarts, seed=seed,
            prior_weight=beta, background_probs=background, **common,
        )
    else:  # M7 uses its confidence score to adjust beta.
        result = adaptive_transformer_guided_gibbs(
            sequences, motif_width, precomputed_priors=priors,
            iterations=iterations, restarts=restarts, seed=seed,
            beta_max=beta, background_probs=background, **common,
        )

    # K-mer and Transformer predictions can also be shown as a sequence logo.
    if result.get("PPM") is None:
        instances = [
            p["Predicted_Motif"] for p in result["predictions"]
            if len(p["Predicted_Motif"]) == motif_width
            and validate_sequence(p["Predicted_Motif"], allow_n=False)
        ]
        if instances:
            result["PPM"] = build_ppm(instances)
            result.setdefault("Consensus_Motif", ppm_to_consensus(result["PPM"]))

    result["Background_Probs"] = background
    result["Transformer_Priors"] = priors
    return result
