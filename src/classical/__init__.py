"""Classical DNA motif discovery algorithms implemented from scratch (M1–M4)."""

from src.classical.em import expectation_maximization
from src.classical.gibbs import gibbs_sampling
from src.classical.kmer import run_kmer_analysis
from src.classical.pwm import (
    build_pfm,
    build_ppm,
    calibrate_pwm_threshold,
    compute_background_probabilities,
    detect_motifs_pwm,
    ppm_to_pwm,
    scan_sequence_pwm,
)

__all__ = [
    "build_pfm",
    "build_ppm",
    "calibrate_pwm_threshold",
    "compute_background_probabilities",
    "detect_motifs_pwm",
    "expectation_maximization",
    "gibbs_sampling",
    "ppm_to_pwm",
    "run_kmer_analysis",
    "scan_sequence_pwm",
]
