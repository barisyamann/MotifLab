# MotifLab

**Hybrid DNA Motif Discovery Using Custom Transformer-Guided Gibbs Sampling**

CENG461 Bioinformatics · Term project · Group 18

MotifLab discovers transcription factor motifs in DNA sequences. It compares classical methods with a custom Transformer that proposes motif positions and guides Gibbs sampling.

[Technical report](MotifLab_Report.pdf) · [Slides (PDF)](MotifLab_Presentation.pdf) · [Slides (PowerPoint)](MotifLab_Presentation.pptx) · [Setup and datasets](Execution_and_Data.md) · [Experiment scripts](scripts/README.md)

## Setup

Run these commands from the project root on macOS or Linux. The supplied checkpoint supports CPU inference.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, create the environment with `py -m venv .venv`, activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell, and run the same installation command.

## Run the demo

Run `python main.py` to compare seven methods on 12 MAX sequences from the validation split. The recorded benchmarks use held-out test data.

Start the browser demo with Streamlit.

```bash
python -m streamlit run app.py
```

Select the synthetic test set, MAX, and 24 sequences. Run standard Gibbs (M3), then guided Gibbs (M6b) on the same sequences. In the alignment view, teal marks the predicted motif interval and purple marks the known interval.

## Compare Gibbs methods

Run these commands in order to compare random initialization, guided initialization and guidance at every update.

```bash
python main.py --method M3 --tf MAX
python main.py --method M6 --tf MAX --beta 0
python main.py --method M6 --tf MAX --beta 1
```

| ID | Method | Implementation |
|---|---|---|
| M1 | K-mer counting | [kmer.py](src/classical/kmer.py) |
| M2 | Position Weight Matrix | [pwm.py](src/classical/pwm.py) |
| M3 | Gibbs Sampling | [gibbs.py](src/classical/gibbs.py) |
| M4 | Expectation-Maximization | [em.py](src/classical/em.py) |
| M5 | Custom Transformer | [transformer.py](src/models/transformer.py) |
| M6 | Transformer-guided Gibbs | [transformer_guided_gibbs.py](src/hybrid/transformer_guided_gibbs.py) |
| M7 | Adaptive guided Gibbs | [adaptive_gibbs.py](src/hybrid/adaptive_gibbs.py) |

M6a uses Transformer predictions to choose starting positions. M6b also uses these predictions during each Gibbs update. M7 adjusts the strength of this guidance based on model confidence.

## Independent detection results

The experiment uses training sequences to learn motif profiles and validation sequences to set detection thresholds. The test set contains 360 sequences with a motif and 90 without one. Each factor uses its own 120 positive examples and the same 90 negative examples. The table shows averages across MAX, CTCF and REST.

| Method | Base-level F1 | Exact start rate | False positive rate |
|---|---:|---:|---:|
| K-mer | 0.2872 | 20.56% | 78.52% |
| Reference PWM | 0.7453 | 71.11% | 19.26% |
| Standard Gibbs | 0.2547 | 0.00% | 79.63% |
| EM | 0.5488 | 5.28% | 44.44% |
| Transformer | 0.6214 | 72.50% | 66.30% |
| M6a | 0.7221 | 71.39% | 26.30% |
| M6b | 0.7356 | 72.50% | 22.59% |
| M7 | 0.7356 | 72.50% | 22.59% |
| MEME | 0.6896 | 50.83% | 31.48% |
| STREME | 0.6289 | 19.72% | 35.56% |

M6b increased base-level F1 by 11.4 percentage points over the Transformer. The 95% confidence interval was 8.2 to 14.7 points across 2,000 paired bootstrap samples. Both methods found the exact start in 72.5% of positive sequences. The false-positive rate fell from 66.30% to 22.59%.

Performance was weaker on new transcription factors. For real ENCODE data, the project measures similarity to JASPAR profiles and distance to the ChIP-seq peak summit. Exact motif positions are unknown in these data.

[Saved results](results/independent_benchmark/summary.csv) · [Results by factor](results/independent_benchmark/per_tf.csv)

## Project structure

Both [main.py](main.py) and [app.py](app.py) call `discover_motif` in [src/discovery.py](src/discovery.py).

| Folder | Contents |
|---|---|
| `src/` | Classical methods, Transformer, hybrid sampling, training and evaluation |
| `ui/` | Streamlit screens and DNA alignment views |
| `scripts/` | Data preparation, training, experiments and figures |
| `data/` | Synthetic sequences, JASPAR profiles and ENCODE data |
| `checkpoints/` | Trained model at `M5_V10_D3_BIO/transformer_best.pt` |
| `results/` | Saved predictions, metrics and plots |
| `tests/` | Automated tests |
| Project root | Report, slides and execution instructions |

## Tests and experiments

Run the test suite from the project root.

```bash
python -m pytest -q
```

The first two scripts below regenerate benchmark files. The last one trains a new model and saves its weights in `checkpoints/retrained/`.

```bash
python scripts/experiments/run_final_benchmark.py
python scripts/experiments/run_independent_benchmark.py
python scripts/training/train_transformer.py
```
