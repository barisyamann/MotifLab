"""Download two additional ENCODE TFs and evaluate frozen discovery methods."""
from __future__ import annotations
import json
import sys
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd

from src.encode_loader import EncodeExperimentSpec, build_encode_dataset
from src.classical.gibbs import gibbs_sampling
from src.classical.em import expectation_maximization
from src.classical.pwm import compute_background_probabilities
from src.dna_utils import reverse_complement
from src.evaluation import compare_ppms
from src.hybrid.adaptive_gibbs import adaptive_transformer_guided_gibbs
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT, extract_transformer_priors, transformer_guided_gibbs
from src.models.transformer import load_transformer_checkpoint

SPECS = [('GATA1','ENCSR000EFT','ENCFF148JKK','K562','MA0035.5'),('FOXA1','ENCSR267DFA','ENCFF367TQC','HepG2','MA0148.5')]


def main():
    data = ROOT/'data/encode_unseen_validation'
    output = ROOT/'results/encode_unseen_validation'
    output.mkdir(parents=True,exist_ok=True)
    if (data/'encode_dataset.csv').exists():
        df=pd.read_csv(data/'encode_dataset.csv')
    else:
        specs=[EncodeExperimentSpec(tf,eid,fid,'GRCh38',cell,'optimal IDR thresholded peaks',f'https://www.encodeproject.org/files/{fid}/@@download/{fid}.bed.gz',f'https://www.encodeproject.org/experiments/{eid}/') for tf,eid,fid,cell,_ in SPECS]
        df,_=build_encode_dataset(specs,data,target_per_tf=200)
    original=pd.read_csv(ROOT/'data/encode_expanded/encode_dataset.csv')
    seen={min(s,reverse_complement(s)) for s in original.Sequence}
    df=df[~df.Sequence.map(lambda s:min(s,reverse_complement(s)) in seen)].copy()
    assert df.TF_Name.nunique()==2
    db=(ROOT/'data/jaspar/JASPAR2024_CORE_vertebrates.meme').read_text()
    model,_=load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT)
    selected = json.loads((ROOT / "results/m7_heldout_tf/selection.json").read_text())
    rows=[]
    for tf,_,_,_,jid in SPECS:
        match=re.search(r'^MOTIF '+re.escape(jid)+r'[^\n]*\nletter-probability matrix:.*?w=\s*(\d+)[^\n]*\n',db,re.M)
        width = int(match.group(1))
        ref = np.array([list(map(float, line.split())) for line in db[match.end():].splitlines()[:width]]).T
        ref/=ref.sum(axis=0,keepdims=True)
        group = df[df.TF_Name == tf]
        seqs = group.Sequence.tolist()
        summit = (group.Peak_Summit - group.Genomic_Start).to_numpy()
        bg = compute_background_probabilities(seqs)
        priors=extract_transformer_priors(seqs,width,model)
        params=dict(iterations=4*len(seqs),restarts=3,background_probs=bg,both_strands=True)
        for seed in (42,43,44):
            for method,run in {
                'M3':lambda:gibbs_sampling(seqs,width,seed=seed,**params),
                'M4':lambda:expectation_maximization(seqs,width,max_iterations=50,restarts=3,seed=seed,background_probs=bg,both_strands=True),
                'M6a':lambda:transformer_guided_gibbs(seqs,width,precomputed_priors=priors,prior_weight=0,seed=seed,**params),
                'M6b':lambda:transformer_guided_gibbs(seqs,width,precomputed_priors=priors,prior_weight=1,seed=seed,**params),
                'M7_default':lambda:adaptive_transformer_guided_gibbs(seqs,width,precomputed_priors=priors,seed=seed,**params),
                'M7_calibrated':lambda:adaptive_transformer_guided_gibbs(seqs,width,precomputed_priors=priors,seed=seed,c_low=selected["c_low"],c_high=selected["c_high"],**params),
            }.items():
                result = run()
                starts = np.array([p['Predicted_Start'] for p in result['predictions']])
                distance = np.abs(starts + width / 2 - summit)
                rows.append(dict(TF=tf,N=len(seqs),Seed=seed,Method=method,JASPAR_r=compare_ppms(result['PPM'],ref)['pearson_r'],Median_Summit_Dist=np.median(distance),Within20=np.mean(distance<=20),Runtime_s=result['Runtime']))
        print(tf,len(seqs),flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(output / 'per_seed.csv', index=False)
    summary = result.groupby(['TF', 'Method'])[['JASPAR_r', 'Median_Summit_Dist', 'Within20', 'Runtime_s']].mean()
    summary.to_csv(output / 'summary.csv')
    print(summary.to_string())


if __name__=='__main__':
    main()
