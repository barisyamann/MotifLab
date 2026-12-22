"""Run installed MEME Suite tools on the same synthetic and biological TF groups."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from scripts.experiments.run_independent_benchmark import evaluate_predictions
from src.classical.pwm import compute_background_probabilities, ppm_to_pwm, scan_sequence_pwm
from src.dna_utils import write_fasta
from src.evaluation import compare_ppms, select_threshold_by_f1
from src.jaspar_loader import load_jaspar_profile

OUT_DIR = ROOT / 'results/meme_baseline'


def find_binary(name):
    local = ROOT / '.tools/meme-5.5.8/bin' / name
    return shutil.which(name) or (str(local) if local.is_file() else None)


def parse_meme_ppm(path):
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    for i, line in enumerate(lines):
        match = re.search(r'letter-probability matrix:.*?w=\s*(\d+)', line)
        if match:
            width = int(match.group(1))
            matrix = [list(map(float, row.split())) for row in lines[i+1:i+1+width]]
            result = np.asarray(matrix, dtype=float).T
            if result.shape == (4, width):
                return result
    return None


def full_tomtom():
    """Compare each discovered motif to JASPAR CORE plus the eight exact reference profiles."""
    binary = find_binary('tomtom')
    database = ROOT / 'data/jaspar/JASPAR2024_CORE_vertebrates.meme'
    if not binary or not database.exists():
        return
    path = OUT_DIR / 'external_benchmark.csv'
    frame = pd.read_csv(path)
    frame = frame.rename(columns={'Tomtom_q': 'Tomtom_q_8_reference_only'})
    frame['Tomtom_q_CORE'] = np.nan
    frame['Tomtom_top_target'] = ''
    for i, row in frame[frame.Status == 'OK'].iterrows():
        method = row.Method.lower()
        directory = OUT_DIR / row.Dataset / row.TF_Name
        query = directory / method / f'{method}.txt'
        dest = directory / f'{method}_tomtom_CORE'
        with (directory / f'{method}_tomtom_CORE.log').open('w') as log:
            subprocess.run([binary, '-oc', str(dest), '-thresh', '1', str(query), str(OUT_DIR/'jaspar.meme'), str(database)], stdout=log, stderr=subprocess.STDOUT, check=True)
        matches = pd.read_csv(dest/'tomtom.tsv', sep='\t', comment='#')
        target = matches[matches.Target_ID == row.TF_Name]
        if not target.empty:
            frame.loc[i, 'Tomtom_q_CORE'] = float(target['q-value'].min())
        if not matches.empty:
            frame.loc[i, 'Tomtom_top_target'] = str(matches.iloc[0].Target_ID)
        print('Tomtom CORE', row.Dataset, row.TF_Name, row.Method, flush=True)
    frame.to_csv(path, index=False)
    status_path = OUT_DIR/'meme_baseline_status.json'
    status = json.loads(status_path.read_text())
    status['tomtom_reference_database'] = str(database.relative_to(ROOT))
    status['tomtom_core_profiles'] = sum(line.startswith('MOTIF ') for line in database.read_text().splitlines())
    status_path.write_text(json.dumps(status, indent=2)+'\n')


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bins = {name: find_binary(name) for name in ('meme', 'streme', 'tomtom')}
    status = {'binaries': bins, 'meme_installed': bool(bins['meme'])}
    (OUT_DIR / 'meme_baseline_status.json').write_text(json.dumps(status, indent=2)+'\n')
    if not (bins['meme'] or bins['streme']):
        raise SystemExit('Install MEME Suite and add its bin directory to PATH.')
    enc = pd.read_csv(ROOT / 'data/encode_expanded/encode_dataset.csv')
    jmeta = json.loads((ROOT / 'data/encode_expanded/jaspar/jaspar_expanded_metadata.json').read_text())
    profiles = {tf: load_jaspar_profile(ROOT / 'data/encode_expanded/jaspar' / (info['jaspar_id']+'.jaspar')).ppm for tf, info in jmeta.items()}
    train, val, test = [pd.read_csv(ROOT / 'data/synthetic' / f'synthetic_dataset_{split}.csv') for split in ('train', 'val', 'test')]
    reference_file = OUT_DIR / 'jaspar.meme'
    with reference_file.open('w') as f:
        f.write('MEME version 5\n\nALPHABET= ACGT\n\nstrands: + -\n\n')
        for tf, ppm in profiles.items():
            f.write(f'MOTIF {tf}\nletter-probability matrix: alength= 4 w= {ppm.shape[1]}\n')
            np.savetxt(f, ppm.T, fmt='%.8f')
            f.write('\n')
    rows = []
    for dataset, tfs in [('ENCODE_discovery', list(profiles)), ('Independent_synthetic', ['MAX', 'CTCF', 'REST'])]:
        for tf in tfs:
            ref = profiles[tf]
            width = ref.shape[1]
            discovery = enc[enc.TF_Name == tf] if dataset == 'ENCODE_discovery' else train[(train.TF_Name == tf) & train.Is_Positive.astype(bool)].sample(n=120, random_state=42)
            directory = OUT_DIR / dataset / tf
            directory.mkdir(parents=True, exist_ok=True)
            fasta = directory / 'discovery.fa'
            write_fasta(list(zip(discovery.Sequence_ID, discovery.Sequence)), fasta)
            bg = compute_background_probabilities(train.Sequence.tolist() if dataset == 'Independent_synthetic' else discovery.Sequence.tolist())
            for method in ('meme', 'streme'):
                if not bins[method]:
                    continue
                output = directory / method
                cmd = ([bins[method], str(fasta), '-dna', '-mod', 'oops', '-nmotifs', '1', '-w', str(width), '-revcomp', '-oc', str(output), '-seed', '42'] if method == 'meme' else
                       [bins[method], '--p', str(fasta), '--dna', '--minw', str(width), '--maxw', str(width), '--nmotifs', '1', '--seed', '42', '--oc', str(output)])
                start = time.perf_counter()
                with (directory / f'{method}.log').open('w') as log:
                    run = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
                elapsed = time.perf_counter()-start
                source = output / f'{method}.txt'
                ppm = parse_meme_ppm(source) if run.returncode == 0 and source.exists() else None
                row = dict(Dataset=dataset, TF_Name=tf, Method=method.upper(), N=len(discovery), Runtime_s=elapsed, Status='OK' if ppm is not None else ('no_motif' if run.returncode == 0 else f'exit_{run.returncode}'))
                if ppm is not None:
                    row['JASPAR_r'] = compare_ppms(ppm, ref)['pearson_r']
                    # MEME text matrices may contain rounded zeros. Smooth only for scanning.
                    scan_ppm = np.maximum(ppm, 1e-8)
                    scan_ppm /= scan_ppm.sum(axis=0, keepdims=True)
                    pwm = ppm_to_pwm(scan_ppm, bg)
                    if dataset == 'ENCODE_discovery':
                        starts = [scan_sequence_pwm(s, pwm, scan_reverse_complement=True)['best_start'] for s in discovery.Sequence]
                        row['Median_Summit_Dist'] = float(np.median(np.abs(np.asarray(starts) + width/2 - (discovery.Peak_Summit-discovery.Genomic_Start))))
                    else:
                        frames = [df[(df.TF_Name == tf) | ~df.Is_Positive.astype(bool)].reset_index(drop=True) for df in (val, test)]
                        hits = [[scan_sequence_pwm(s, pwm, scan_reverse_complement=True) for s in frame.Sequence] for frame in frames]
                        threshold = select_threshold_by_f1([h['best_score'] for h in hits[0]], frames[0].Is_Positive)['threshold']
                        row.update(evaluate_predictions(frames[1], [h['best_start'] for h in hits[1]], [h['best_score'] for h in hits[1]], width, threshold))
                    if bins['tomtom']:
                        tomtom_dir = directory / (method+'_tomtom')
                        with (directory / f'{method}_tomtom.log').open('w') as log:
                            subprocess.run([bins['tomtom'], '-oc', str(tomtom_dir), '-thresh', '1', str(source), str(reference_file)], stdout=log, stderr=subprocess.STDOUT, check=False)
                        table = tomtom_dir / 'tomtom.tsv'
                        if table.exists():
                            matches = pd.read_csv(table, sep='\t', comment='#')
                            target = matches[matches['Target_ID'] == tf]
                            if not target.empty:
                                row['Tomtom_q'] = float(target['q-value'].min())
                rows.append(row)
                pd.DataFrame(rows).to_csv(OUT_DIR / 'external_benchmark.csv', index=False)
                print(row, flush=True)
    status['completed_runs'] = sum(r['Status'] == 'OK' for r in rows)
    status['total_runs'] = len(rows)
    (OUT_DIR / 'meme_baseline_status.json').write_text(json.dumps(status, indent=2)+'\n')


if __name__ == '__main__':
    if "--tomtom-only" not in sys.argv:
        main()
    full_tomtom()
