"""Export comparison plots from the extended experiment tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/extended_plots'
OUT.mkdir(parents=True, exist_ok=True)


def main():
    external = pd.read_csv(ROOT/'results/meme_baseline/external_benchmark.csv')
    independent = pd.read_csv(ROOT/'results/independent_benchmark/summary.csv')
    ext = external[external.Dataset=='Independent_synthetic'].groupby('Method')[['Base_F1','Negative_FP']].mean().reset_index()
    data = pd.concat([independent[['Method','Base_F1','Negative_FP']],ext]).sort_values('Base_F1')
    fig, axes = plt.subplots(1,2,figsize=(11,5.4),sharey=True,constrained_layout=True)
    colors = ['#18766f' if m.startswith(('M6','M7')) else '#657a91' for m in data.Method]
    for ax, metric, title in zip(axes, ['Base_F1','Negative_FP'], ['Base-level F1','Negative false-positive rate']):
        bars = ax.barh(data.Method,data[metric],color=colors)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
        ax.set(xlim=(0,1.08),title=title,xlabel='Fraction')
        ax.grid(axis='x',alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('Independent sequence detection | Frozen profiles and validation thresholds')
    fig.savefig(OUT / 'independent_detection.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    m7=pd.read_csv(ROOT/'results/m7_benchmark/m7_encode_8tf.csv')
    enc=external[external.Dataset=='ENCODE_discovery'][['TF_Name','Method','JASPAR_r']]
    data=pd.concat([m7[['TF_Name','Method','JASPAR_r']],enc])
    pivot=data.pivot(index='TF_Name',columns='Method',values='JASPAR_r').reindex(['MAX','CTCF','REST','YY1','GABPA','ELF1','EGR1','ATF2'])
    selected=['M6a_InitOnly','M6b_Guided_b1','M7_Adaptive','MEME','STREME']
    fig,ax=plt.subplots(figsize=(12,5),constrained_layout=True)
    pivot[selected].plot.bar(ax=ax,rot=0,color=['#91a6b7','#397996','#18766f','#c47c3b','#a99b58'])
    ax.axvline(2.5,color='black',ls='--',alpha=.6)
    ax.set(xlabel='Transcription factor',ylabel='Aligned JASPAR Pearson r',ylim=(0,1.1),title='Real ENCODE motif recovery | 1,900 peaks, fixed motif widths')
    ax.legend(loc='lower left', ncol=5, fontsize=8)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(OUT / 'encode_external_comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    heldout=pd.read_csv(ROOT/'results/m7_heldout_tf/per_seed.csv')
    pivot=heldout.groupby(['TF','Method']).Exact_Start.mean().unstack()
    fig,ax=plt.subplots(figsize=(9,4.8),constrained_layout=True)
    pivot.plot.bar(ax=ax,rot=0)
    ax.set(ylabel='Exact start accuracy',xlabel='Held-out TF',ylim=(0,1),title='Synthetic transfer | 4 unseen TFs, 3 GC levels, 3 sampling seeds')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(OUT / 'heldout_tf_transfer.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    main()
