"""Exploratory M7 validation: frozen schedule, new synthetic unseen-TF data, mutation and seed sweeps."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.classical.gibbs import gibbs_sampling
from src.classical.pwm import compute_background_probabilities
from src.dataset_generator import generate_background_sequence, mutate_motif
from src.dna_utils import reverse_complement
from src.evaluation import compare_ppms
from src.hybrid.adaptive_gibbs import adaptive_transformer_guided_gibbs, compute_group_prior_confidence
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT, extract_transformer_priors, transformer_guided_gibbs
from src.jaspar_loader import load_jaspar_profile, sample_motif_from_ppm
from src.models.transformer import load_transformer_checkpoint


def main():
    out = ROOT / 'results/m7_validation'
    out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((ROOT / 'data/encode_expanded/jaspar/jaspar_expanded_metadata.json').read_text())
    profiles = {tf: load_jaspar_profile(ROOT / 'data/encode_expanded/jaspar' / (m['jaspar_id'] + '.jaspar')).ppm for tf, m in metadata.items()}
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT)
    rng = np.random.default_rng(20261218)
    novel = []
    for tf in ('YY1', 'GABPA', 'ELF1', 'EGR1', 'ATF2'):
        ppm = profiles[tf]
        for gc in (0.35, 0.5, 0.75):
            for i in range(40):
                motif = mutate_motif(sample_motif_from_ppm(ppm, rng), 0.2, rng)
                if rng.random() < 0.5:
                    motif = reverse_complement(motif)
                start = int(rng.integers(129 - len(motif)))
                background = generate_background_sequence(128, rng, gc)
                novel.append(dict(TF_Name=tf, Sequence=background[:start]+motif+background[start+len(motif):], Motif_Start=start, GC=gc, Mutation_Rate=0.2))
    novel_df = pd.DataFrame(novel)
    novel_df.to_csv(out / 'novel_synthetic.csv', index=False)
    mut = pd.read_csv(ROOT / 'data/synthetic/test_mutation_variants.csv')
    rows = []
    for dataset, df, condition in [('new_unseen_tf', novel_df, 'GC'), ('paired_mutations', mut, 'Mutation_Rate')]:
        for (tf, value), group in df.groupby(['TF_Name', condition]):
            seqs = group.Sequence.tolist()
            width = profiles[tf].shape[1]
            truth = group.Motif_Start.to_numpy()
            priors = extract_transformer_priors(seqs, width, model)
            confidence = compute_group_prior_confidence(priors['prior_probs'], priors['presence_probs'])['group_confidence']
            bg = compute_background_probabilities(seqs)
            params = dict(iterations=5*len(seqs), restarts=3, background_probs=bg, both_strands=True)
            for seed in (42, 43, 44):
                methods = {
                    'M3': lambda: gibbs_sampling(seqs, width, seed=seed, **params),
                    'M6a': lambda: transformer_guided_gibbs(seqs, width, precomputed_priors=priors, prior_weight=0, seed=seed, **params),
                    'M6b': lambda: transformer_guided_gibbs(seqs, width, precomputed_priors=priors, prior_weight=1, seed=seed, **params),
                    'M7': lambda: adaptive_transformer_guided_gibbs(seqs, width, precomputed_priors=priors, seed=seed, **params),
                }
                for method, run in methods.items():
                    result = run()
                    starts = np.array([p['Predicted_Start'] for p in result['predictions']])
                    overlap = np.maximum(0, width - np.abs(starts-truth))
                    rows.append(dict(Dataset=dataset, TF=tf, Condition=condition, Value=value, Seed=seed, Method=method, N=len(seqs), Exact_Start=np.mean(starts==truth), Base_F1=np.mean(overlap/width), MAE=np.mean(np.abs(starts-truth)), JASPAR_r=compare_ppms(result['PPM'], profiles[tf])['pearson_r'], Confidence=confidence, Runtime_s=result['Runtime']))
            print(dataset, tf, value, flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(out / 'per_seed.csv', index=False)
    summary = result.groupby(['Dataset', 'Method'])[['Exact_Start', 'Base_F1', 'MAE', 'JASPAR_r', 'Runtime_s']].agg(['mean', 'std'])
    summary.to_csv(out / 'summary.csv')
    print(summary.to_string())


if __name__ == '__main__':
    main()
