# Experiment scripts

Run each command from the project root with the virtual environment active. The algorithms are in [src](../src/). These scripts run them on different datasets and save the results.

For a quick demo, use `python main.py` or `python -m streamlit run app.py`. Both commands use the included model.

## Run the independent detection benchmark

```bash
python scripts/experiments/run_independent_benchmark.py
```

The script writes predictions and metrics to [results/independent_benchmark](../results/independent_benchmark/). Running a benchmark again can replace earlier results. See the [execution guide](../submission/Execution_and_Data.md) for setup, data sources and the external MEME Suite comparison.

## Script index

| Folder | Scripts | Purpose |
|---|---|---|
| `data` | [prepare_data.py](data/prepare_data.py) | Prepare JASPAR profiles, synthetic DNA and ENCODE sequences |
| `data` | [validate_data.py](data/validate_data.py) | Check the datasets for errors |
| `data` | [recover_d3_bio.py](data/recover_d3_bio.py) | Verify or recover the final training set |
| `data` | [prepare_encode_expanded.py](data/prepare_encode_expanded.py), [add_unseen_tfs.py](data/add_unseen_tfs.py) | Extend the ENCODE dataset and add new transcription factors |
| `training` | [train_transformer.py](training/train_transformer.py) | Train the final Transformer architecture |
| `experiments` | [tune_m6_validation.py](experiments/tune_m6_validation.py) | Choose hybrid parameters on validation data |
| `experiments` | [run_final_benchmark.py](experiments/run_final_benchmark.py) | Run the original M1–M6 benchmarks |
| `experiments` | [run_independent_benchmark.py](experiments/run_independent_benchmark.py) | Evaluate motif detection on independent test sequences |
| `experiments` | [run_encode_expanded_benchmark.py](experiments/run_encode_expanded_benchmark.py), [compare_adaptive_encode.py](experiments/compare_adaptive_encode.py) | Compare methods on ENCODE data |
| `experiments` | [run_m7_validation.py](experiments/run_m7_validation.py), [run_m7_heldout_tf.py](experiments/run_m7_heldout_tf.py), [run_new_encode_tf.py](experiments/run_new_encode_tf.py) | Evaluate M7 on validation data and new factors |
| `experiments` | [install_meme_suite.sh](experiments/install_meme_suite.sh), [run_meme_external_baseline.py](experiments/run_meme_external_baseline.py) | Install MEME Suite and run the external comparison |
| `checks` | [check_convergence.py](checks/check_convergence.py) | Measure convergence and the effect of each model component |
| `checks` | [check_benchmarks.py](checks/check_benchmarks.py) | Check statistics, runtime and ENCODE results |
| `visuals` | [generate_logos_and_varlen.py](visuals/generate_logos_and_varlen.py) | Generate sequence logos and test different sequence lengths |
| `visuals` | [run_ism_explainability.py](visuals/run_ism_explainability.py) | Measure how single-base changes affect predictions |
| `visuals` | [plot_extended_results.py](visuals/plot_extended_results.py) | Plot comparisons across experiments |
