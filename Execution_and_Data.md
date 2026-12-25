# MotifLab — execution and dataset availability

CENG461 Bioinformatics · Group 18 · Term project · W14 (25 December 2026)

## Run the project

After cloning the repository or extracting the submission archive, open the folder containing `main.py` and run the following commands. Python 3.14 was used for the local verification. The requirements file lists the runtime dependencies, and `requirements-lock.txt` records the local environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
streamlit run app.py
```

On Windows, activate with `.venv\Scripts\activate`. The final Transformer checkpoint is included and CPU inference works without training the model again. The interface requires the packaged data files. The terminal demo uses a small validation group; the recorded full benchmark values are in `results/`.

Examples:

```bash
python main.py --method M3 --tf MAX
python main.py --method M6 --tf MAX --beta 0
python main.py --method M6 --tf MAX --beta 1
python main.py --method M7 --tf MAX
python -m pytest -q
```

## Source and experiment files

| Location | Purpose |
|---|---|
| `main.py`, `app.py` | Terminal and Streamlit entry points |
| `ui/` | DNA input, discovery display and benchmark charts |
| `src/classical/` | M1 k-mer, M2 PWM, M3 Gibbs, M4 EM |
| `src/models/` | Custom multi-head attention, tokenization and Transformer encoder |
| `src/hybrid/` | Transformer-guided Gibbs and adaptive prior schedule |
| `src/training.py`, `src/torch_dataset.py` | Neural training and dataset handling |
| `scripts/data/` | Data preparation and integrity checks |
| `scripts/training/` | Final Transformer training |
| `scripts/experiments/` | Benchmarks, validation calibration and biological tests |
| `scripts/checks/`, `scripts/visuals/` | Statistical analysis and figures |
| `checkpoints/M5_V10_D3_BIO/transformer_best.pt` | Final frozen Transformer |
| `results/` | Recorded experiment tables and plots |
| Project root | Technical report, presentation and this guide |

Reproduce the main analyses as needed (the following scripts write their corresponding result files):

```bash
python scripts/data/recover_d3_bio.py
python scripts/experiments/run_final_benchmark.py
python scripts/experiments/run_independent_benchmark.py
python scripts/experiments/run_m7_validation.py
python scripts/experiments/run_m7_heldout_tf.py
python scripts/visuals/plot_extended_results.py
```

The external MEME tools are separate software (version 5.5.8 in the recorded experiment). To rebuild and reproduce the external comparison:

```bash
bash scripts/experiments/install_meme_suite.sh
python scripts/experiments/run_meme_external_baseline.py
```

The installation script downloads the official MEME source and verifies the expected source package hash. To retrain the final architecture, run `python scripts/training/train_transformer.py`. The new checkpoint is saved separately from the recorded model. Training histories and comparison metrics accompany the results. See `scripts/README.md` for the complete experiment index.

## Local datasets included in the source archive

- `data/jaspar/`: versioned PFM files for MAX (MA0058.4), CTCF (MA0139.2), REST (MA0138.2), and the JASPAR 2024 CORE vertebrate MEME collection.
- `data/synthetic/`: original train, validation, test, FASTA, masks and mutation variants.
- `data/synthetic_scaled/D3_BIO_train.csv`: final 30,000 training sequences. File SHA-256 `f7eaec0ce207d48caf057791ec3ec9015bc396c3525002a3694a947863dcdce1`. Tensor hash `d19f466892f6546a9a68bd1eaedaea7c7d38679f3868d03fc76a0a55fd670def` matches the frozen checkpoint.
- `data/synthetic_scaled/val_bio_challenging.csv`: challenging validation set.
- `data/encode_expanded/`: 1,900 GRCh38 windows across eight TFs with source accessions and profiles.
- `data/encode_unseen_validation/`: 400 additional FOXA1/GATA1 windows with exact ENCODE accessions.

The 600-sequence original ENCODE subset is also included for reproduction of the earlier experiment. The expanded and additional datasets yield 2,300 distinct evaluated sequences across ten TFs.

## External sources and links

- [JASPAR 2024 release](https://jaspar2024.elixir.no/downloads/)
- [JASPAR MAX profile](https://jaspar.elixir.no/matrix/MA0058.4/), [CTCF profile](https://jaspar.elixir.no/matrix/MA0139.2/), [REST profile](https://jaspar.elixir.no/matrix/MA0138.2/)
- [ENCODE portal](https://www.encodeproject.org/)
- [Ensembl REST service](https://rest.ensembl.org/) and [UCSC sequence API](https://api.genome.ucsc.edu/)
- [MEME Suite documentation](https://meme-suite.org/meme/doc/overview.html)

| TF | ENCODE experiment | IDR peak file |
|---|---|---|
| MAX | [ENCSR158LJN](https://www.encodeproject.org/experiments/ENCSR158LJN/) | [ENCFF266YHW](https://www.encodeproject.org/files/ENCFF266YHW/) |
| CTCF | [ENCSR000DWE](https://www.encodeproject.org/experiments/ENCSR000DWE/) | [ENCFF778KEG](https://www.encodeproject.org/files/ENCFF778KEG/) |
| REST | [ENCSR054JMQ](https://www.encodeproject.org/experiments/ENCSR054JMQ/) | [ENCFF572YTS](https://www.encodeproject.org/files/ENCFF572YTS/) |
| YY1 | [ENCSR000BKU](https://www.encodeproject.org/experiments/ENCSR000BKU/) | [ENCFF074OAM](https://www.encodeproject.org/files/ENCFF074OAM/) |
| GABPA | [ENCSR000BLO](https://www.encodeproject.org/experiments/ENCSR000BLO/) | [ENCFF489EME](https://www.encodeproject.org/files/ENCFF489EME/) |
| ELF1 | [ENCSR744CXJ](https://www.encodeproject.org/experiments/ENCSR744CXJ/) | [ENCFF763MXW](https://www.encodeproject.org/files/ENCFF763MXW/) |
| EGR1 | [ENCSR000BNE](https://www.encodeproject.org/experiments/ENCSR000BNE/) | [ENCFF566PRZ](https://www.encodeproject.org/files/ENCFF566PRZ/) |
| ATF2 | [ENCSR014ARU](https://www.encodeproject.org/experiments/ENCSR014ARU/) | [ENCFF121HYT](https://www.encodeproject.org/files/ENCFF121HYT/) |
| FOXA1 (HepG2) | [ENCSR267DFA](https://www.encodeproject.org/experiments/ENCSR267DFA/) | [ENCFF367TQC](https://www.encodeproject.org/files/ENCFF367TQC/) |
| GATA1 (K562) | [ENCSR000EFT](https://www.encodeproject.org/experiments/ENCSR000EFT/) | [ENCFF148JKK](https://www.encodeproject.org/files/ENCFF148JKK/) |

The record-level `Source_URL`, `Experiment_Accession`, `File_Accession`, assembly and genomic coordinate columns are available in each ENCODE CSV. The profile identifiers are stored in the JASPAR metadata. The report bibliography cites the algorithms, datasets and software used in the project.
