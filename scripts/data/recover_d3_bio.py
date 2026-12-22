"""Recover the original final training dataset and verify file, tensor and split hashes."""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pandas as pd
from src.dna_utils import reverse_complement
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT
from src.models.transformer import load_transformer_checkpoint
from src.scaled_dataset import extend_biological_dataset_nested, sha256_file
from src.torch_dataset import MotifSequenceDataset
from src.training import compute_dataset_hash


def main():
    data = ROOT/'data/synthetic_scaled'
    target = data/'D3_BIO_train.csv'
    expected_file_hash = 'f7eaec0ce207d48caf057791ec3ec9015bc396c3525002a3694a947863dcdce1'
    if not target.exists():
        extend_biological_dataset_nested(data/'D2_BIO_train.csv', 30000, target, seed=3027, val_bio_csv=data/'val_bio_challenging.csv')
    ds = MotifSequenceDataset(target)
    _, checkpoint = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT)
    digest = compute_dataset_hash(ds)
    metrics = dict(path=str(target.relative_to(ROOT)), num_sequences=len(ds), sha256=sha256_file(target), expected_sha256=expected_file_hash, dataset_hash=digest, checkpoint_dataset_hash=checkpoint['dataset_hash'], checkpoint_match=digest==checkpoint['dataset_hash'])
    sequences = set(ds.sequences)
    for name in ('val','test'):
        protected = set(pd.read_csv(ROOT/'data/synthetic'/f'synthetic_dataset_{name}.csv').Sequence)
        protected |= {reverse_complement(s) for s in protected}
        metrics[name+'_exact_or_rc_overlap']=len(sequences&protected)
    print(json.dumps(metrics,indent=2))
    assert len(ds)==30000 and metrics['sha256']==expected_file_hash and metrics['checkpoint_match']
    assert metrics['val_exact_or_rc_overlap']==metrics['test_exact_or_rc_overlap']==0


if __name__ == '__main__':
    main()
