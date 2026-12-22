"""Fit motif profiles on training groups, calibrate presence on validation, test frozen profiles."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts.experiments.run_final_benchmark import TF_JASPAR
from src.classical.em import expectation_maximization
from src.classical.gibbs import gibbs_sampling
from src.classical.kmer import localize_kmer_motif, run_kmer_analysis
from src.classical.pwm import compute_background_probabilities, ppm_to_pwm, scan_sequence_pwm
from src.dna_utils import create_motif_mask, reverse_complement
from src.evaluation import evaluate_localization, select_threshold_by_f1
from src.hybrid.adaptive_gibbs import adaptive_transformer_guided_gibbs
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT, extract_transformer_priors, transformer_guided_gibbs
from src.jaspar_loader import load_jaspar_profile
from src.models.transformer import load_transformer_checkpoint


def evaluate_predictions(frame, starts, scores, width, threshold):
    labels = frame.Is_Positive.astype(bool).to_numpy()
    truth = np.stack([create_motif_mask(len(s), int(a), int(b)) if positive else np.zeros(len(s), dtype=np.int8)
                      for s, a, b, positive in zip(frame.Sequence, frame.Motif_Start, frame.Motif_End, labels)])
    predictions = np.stack([create_motif_mask(len(s), int(a), int(a) + width) if a >= 0 and score >= threshold else np.zeros(len(s), dtype=np.int8)
                            for s, a, score in zip(frame.Sequence, starts, scores)])
    result = evaluate_localization(truth, predictions)
    return dict(Base_F1=result['base_level_all']['f1'], Base_IoU=result['base_level_all']['iou'],
                Exact_Start=result['positive_localization']['exact_start_accuracy'],
                Presence_F1=result['sequence_level']['f1'],
                Negative_FP=result['negative_analysis']['false_positive_sequence_rate'])


def paired_bootstrap(predictions, draws=2000, seed=2026):
    """Stratified paired bootstrap conditional on the frozen profiles and thresholds."""
    rng = np.random.default_rng(seed)
    methods = list(predictions.Method.unique())
    tfs = list(predictions.TF.unique())
    negative = predictions[~predictions.Is_Positive].Sequence_ID.unique()
    negative_draws = rng.integers(len(negative), size=(draws, len(negative)))
    distributions = {method: [] for method in methods}
    for tf in tfs:
        positive = predictions[(predictions.TF == tf) & predictions.Is_Positive].Sequence_ID.unique()
        positive_draws = rng.integers(len(positive), size=(draws, len(positive)))
        indices = np.concatenate([positive_draws, negative_draws+len(positive)], axis=1)
        for method in methods:
            frame = predictions[(predictions.TF == tf) & (predictions.Method == method)].set_index('Sequence_ID').loc[list(positive)+list(negative)]
            ts, te, ps, pe = [frame[column].to_numpy() for column in ('True_Start','True_End','Predicted_Start','Predicted_End')]
            overlap = np.maximum(0, np.minimum(te, pe)-np.maximum(ts, ps))
            denom = (te-ts)+(pe-ps)
            f1 = 2*overlap[indices].sum(axis=1)/denom[indices].sum(axis=1)
            exact = (ts[:len(positive)] == ps[:len(positive)])[positive_draws].mean(axis=1)
            distributions[method].append(np.stack([f1, exact]))
    means = {method: np.mean(groups, axis=0) for method, groups in distributions.items()}
    rows = []
    for a, b in [('M6b_Guided','M5_Transformer'), ('M6b_Guided','M3_Gibbs'), ('M6b_Guided','M2_Reference_PWM'), ('M7_Adaptive','M6b_Guided')]:
        diff = means[a]-means[b]
        for metric, values in zip(('Base_F1','Exact_Start'), diff):
            lo, hi = np.quantile(values, [0.025, 0.975])
            rows.append(dict(Method=a, Comparator=b, Metric=metric, Bootstrap_Mean=values.mean(), CI_95_Low=lo, CI_95_High=hi, Draws=draws))
    return pd.DataFrame(rows)


def main():
    data = ROOT / 'data/synthetic'
    train, val, test = [pd.read_csv(data / f'synthetic_dataset_{split}.csv') for split in ('train', 'val', 'test')]
    canonical = lambda frame: {min(s, reverse_complement(s)) for s in frame.Sequence}
    assert not canonical(train) & canonical(test)
    assert not canonical(val) & canonical(test)
    assert not canonical(train) & canonical(val)
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT)
    bg = compute_background_probabilities(train.Sequence.tolist())
    rows = []
    prediction_rows = []
    for tf, jid in TF_JASPAR.items():
        reference = load_jaspar_profile(ROOT / 'data/jaspar' / f'{jid}.jaspar').ppm
        width = reference.shape[1]
        # Equal discovery budget to the original positive-only experiment.
        discovery = train[(train.TF_Name == tf) & train.Is_Positive.astype(bool)].sample(n=120, random_state=42)
        seqs = discovery.Sequence.tolist()
        valid, heldout = [df[(df.TF_Name == tf) | ~df.Is_Positive.astype(bool)].reset_index(drop=True) for df in (val, test)]
        params = dict(iterations=600, restarts=3, seed=42, background_probs=bg, both_strands=True)
        priors = extract_transformer_priors(seqs, width, model)
        kmer = run_kmer_analysis(seqs, width, background_probs=bg, both_strands=True)['Consensus_Motif']
        profiles = {'M2_Reference_PWM': reference,
                    'M3_Gibbs': gibbs_sampling(seqs, width, **params)['PPM'],
                    'M4_EM': expectation_maximization(seqs, width, max_iterations=50, restarts=3, seed=42, background_probs=bg, both_strands=True)['PPM'],
                    'M6a_InitOnly': transformer_guided_gibbs(seqs, width, precomputed_priors=priors, prior_weight=0, **params)['PPM'],
                    'M6b_Guided': transformer_guided_gibbs(seqs, width, precomputed_priors=priors, prior_weight=1, **params)['PPM'],
                    'M7_Adaptive': adaptive_transformer_guided_gibbs(seqs, width, precomputed_priors=priors, **params)['PPM']}
        for method in ['M1_Kmer', 'M5_Transformer', *profiles]:
            outputs = []
            for frame in (valid, heldout):
                start_time = time.perf_counter()
                if method == 'M1_Kmer':
                    hits = localize_kmer_motif(frame.Sequence.tolist(), kmer, scan_reverse_complement=True)
                    starts = [h['Predicted_Start'] for h in hits]
                    scores = [h['Score'] for h in hits]
                elif method == 'M5_Transformer':
                    prior = extract_transformer_priors(frame.Sequence.tolist(), width, model)
                    starts, scores = prior['top1_starts'], prior['presence_probs']
                else:
                    pwm = ppm_to_pwm(profiles[method], bg)
                    hits = [scan_sequence_pwm(s, pwm, scan_reverse_complement=True) for s in frame.Sequence]
                    starts, scores = [h['best_start'] for h in hits], [h['best_score'] for h in hits]
                outputs.append((starts, scores, time.perf_counter() - start_time))
            threshold = select_threshold_by_f1(outputs[0][1], valid.Is_Positive)['threshold']
            metrics = evaluate_predictions(heldout, *outputs[1][:2], width, threshold)
            for (_, record), start, score in zip(heldout.iterrows(), outputs[1][0], outputs[1][1]):
                present = int(start >= 0 and score >= threshold)
                prediction_rows.append(dict(TF=tf, Method=method, Sequence_ID=record.Sequence_ID,
                                            Is_Positive=bool(record.Is_Positive), True_Start=int(record.Motif_Start),
                                            True_End=int(record.Motif_End), Predicted_Start=int(start) if present else -1,
                                            Predicted_End=int(start)+width if present else -1, Score=float(score), Threshold=threshold))
            rows.append(dict(TF=tf, Method=method, Discovery_N=len(discovery), Validation_N=len(valid), Test_N=len(heldout), Threshold=threshold, Test_Runtime_s=outputs[1][2], **metrics))
        print(f'{tf}: complete', flush=True)
    out = ROOT / 'results/independent_benchmark'
    out.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(out / 'per_tf.csv', index=False)
    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(out / 'predictions.csv', index=False)
    paired_bootstrap(predictions).to_csv(out / 'paired_bootstrap.csv', index=False)
    summary = result.groupby('Method')[['Base_F1', 'Base_IoU', 'Exact_Start', 'Presence_F1', 'Negative_FP', 'Test_Runtime_s']].mean()
    summary.to_csv(out / 'summary.csv')
    print(summary.to_string())


if __name__ == '__main__':
    main()
