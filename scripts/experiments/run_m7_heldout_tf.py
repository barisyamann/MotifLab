"""Select M7 confidence thresholds on calibration TFs, then evaluate four new TFs."""
from __future__ import annotations
import json
import re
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
from src.evaluation import compare_ppms, pearson_correlation
from src.hybrid.adaptive_gibbs import adaptive_transformer_guided_gibbs, compute_group_prior_confidence
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT, extract_transformer_priors, transformer_guided_gibbs
from src.jaspar_loader import load_jaspar_profile, sample_motif_from_ppm
from src.models.transformer import load_transformer_checkpoint


def main():
    out = ROOT/'results/m7_heldout_tf'
    out.mkdir(parents=True, exist_ok=True)
    calibration_ids = {'MAX':'MA0058.4','CTCF':'MA0139.2','REST':'MA0138.2','YY1':'MA0095.2','GABPA':'MA0062.4'}
    test_ids = {'FOXA1':'MA0148.5','GATA1':'MA0035.5','SOX2':'MA0143.5','HNF4A':'MA0114.5'}
    profiles = {tf:load_jaspar_profile(ROOT/'data/encode_expanded/jaspar'/f'{jid}.jaspar').ppm for tf,jid in calibration_ids.items()}
    db = (ROOT/'data/jaspar/JASPAR2024_CORE_vertebrates.meme').read_text()
    for tf,jid in test_ids.items():
        match = re.search(r'^MOTIF '+re.escape(jid)+r'[^\n]*\nletter-probability matrix:.*?w=\s*(\d+)[^\n]*\n',db,re.M)
        width = int(match.group(1))
        profiles[tf] = np.asarray([list(map(float,line.split())) for line in db[match.end():].splitlines()[:width]]).T
        profiles[tf] /= profiles[tf].sum(axis=0,keepdims=True)
    model,_ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT)
    def generate(tfs, seed):
        rng=np.random.default_rng(seed)
        rows=[]
        for tf in tfs:
            ppm=profiles[tf]
            for gc in (0.35,0.5,0.75):
                for i in range(40):
                    motif=mutate_motif(sample_motif_from_ppm(ppm,rng),0.1 if i%2==0 else 0.2,rng)
                    if rng.random()<0.5:
                        motif=reverse_complement(motif)
                    start=int(rng.integers(129-len(motif)))
                    seq=generate_background_sequence(128,rng,gc)
                    rows.append(dict(TF=tf,GC=gc,Sequence=seq[:start]+motif+seq[start+len(motif):],Start=start))
        return pd.DataFrame(rows)
    calibration=generate(calibration_ids,20261219)
    calibration.to_csv(out/'calibration.csv',index=False)
    def groups(frame):
        for (tf,gc),group in frame.groupby(['TF','GC']):
            seqs = group.Sequence.tolist()
            width = profiles[tf].shape[1]
            truth = group.Start.to_numpy()
            priors=extract_transformer_priors(seqs,width,model)
            params=dict(iterations=len(seqs)*5,restarts=3,both_strands=True,background_probs=compute_background_probabilities(seqs))
            yield tf,gc,seqs,width,truth,priors,params
    candidates=[(lo,hi) for lo in (0.5,0.65,0.75) for hi in (0.8,0.86,0.95) if lo<hi]
    scores={c:[] for c in candidates}
    for tf,gc,seqs,width,truth,priors,params in groups(calibration):
        for lo,hi in candidates:
            r=adaptive_transformer_guided_gibbs(seqs,width,precomputed_priors=priors,c_low=lo,c_high=hi,seed=42,**params)
            pred=np.asarray([x['Predicted_Start'] for x in r['predictions']])
            scores[(lo,hi)].append(float(np.mean(pred==truth)))
    selection=max(candidates,key=lambda c:(np.mean(scores[c]),-abs(c[0]-.65)-abs(c[1]-.86)))
    pd.DataFrame([dict(c_low=lo,c_high=hi,Calibration_Exact=float(np.mean(scores[(lo,hi)]))) for lo,hi in candidates]).to_csv(out/'calibration_grid.csv',index=False)
    (out/'selection.json').write_text(json.dumps(dict(c_low=selection[0],c_high=selection[1],calibration_ids=calibration_ids,test_ids=test_ids,selection_metric='macro exact start'),indent=2)+'\n')
    print('Frozen selection', selection,flush=True)
    test=generate(test_ids,20261220)
    test.to_csv(out/'heldout.csv',index=False)
    rows=[]
    for tf,gc,seqs,width,truth,priors,params in groups(test):
        confidence=compute_group_prior_confidence(priors['prior_probs'],priors['presence_probs'])['group_confidence']
        neural_exact=float(np.mean(np.asarray(priors['top1_starts'])==truth))
        for seed in (42,43,44):
            for method,fn in {
                'M3':lambda:gibbs_sampling(seqs,width,seed=seed,**params),
                'M6a':lambda:transformer_guided_gibbs(seqs,width,precomputed_priors=priors,prior_weight=0,seed=seed,**params),
                'M6b':lambda:transformer_guided_gibbs(seqs,width,precomputed_priors=priors,prior_weight=1,seed=seed,**params),
                'M7_default':lambda:adaptive_transformer_guided_gibbs(seqs,width,precomputed_priors=priors,seed=seed,**params),
                'M7_calibrated':lambda:adaptive_transformer_guided_gibbs(seqs,width,precomputed_priors=priors,seed=seed,c_low=selection[0],c_high=selection[1],**params),
            }.items():
                r = fn()
                pred = np.asarray([x['Predicted_Start'] for x in r['predictions']])
                error = np.abs(pred - truth)
                rows.append(dict(TF=tf,GC=gc,Seed=seed,Method=method,Exact_Start=float(np.mean(error==0)),Base_F1=float(np.mean(np.maximum(0,1-error/width))),JASPAR_r=compare_ppms(r['PPM'],profiles[tf])['pearson_r'],Confidence=confidence,M5_Exact=neural_exact,Runtime_s=r['Runtime']))
        print(tf,gc,flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'per_seed.csv', index=False)
    df.groupby('Method')[['Exact_Start','Base_F1','JASPAR_r','Runtime_s']].mean().to_csv(out/'summary.csv')
    unique=df.drop_duplicates(['TF','GC'])
    (out/'confidence.json').write_text(json.dumps({'group_confidence_vs_M5_exact_r':pearson_correlation(unique.Confidence,unique.M5_Exact),'N_groups':len(unique)},indent=2)+'\n')
    print(pd.read_csv(out/'summary.csv').to_string(index=False))


if __name__=='__main__':
    main()
