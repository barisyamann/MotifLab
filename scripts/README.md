# Deney dosyaları

Algoritmaların kendisi `src/` içindedir. Bu klasör, onları farklı veri ve ayarlarla çalıştırmak için kullanılan Python betiklerini içerir. Komutları proje kökünden çalıştır.

| Klasör | Dosya | İşlev |
|---|---|---|
| `data` | `prepare_data.py` | JASPAR, sentetik ve ENCODE veri hazırlama |
| `data` | `validate_data.py` | Veri doğrulama |
| `data` | `recover_d3_bio.py` | Son eğitim veri setini doğrulama/kurtarma |
| `data` | `prepare_encode_expanded.py`, `add_unseen_tfs.py` | ENCODE kapsamını genişletme |
| `training` | `train_transformer.py` | Final Transformer eğitimi |
| `experiments` | `tune_m6_validation.py` | Hibrit parametre seçimi |
| `experiments` | `run_final_benchmark.py` | Orijinal M1–M6 deneyleri |
| `experiments` | `run_independent_benchmark.py` | Bağımsız motif tespit deneyi |
| `experiments` | `run_encode_expanded_benchmark.py`, `compare_adaptive_encode.py` | ENCODE karşılaştırmaları |
| `experiments` | `run_m7_validation.py`, `run_m7_heldout_tf.py`, `run_new_encode_tf.py` | M7 ve yeni TF deneyleri |
| `experiments` | `install_meme_suite.sh`, `run_meme_external_baseline.py` | MEME Suite kurulumu ve karşılaştırma |
| `checks` | `check_convergence.py` | Ablation ve yakınsama |
| `checks` | `check_benchmarks.py` | İstatistik, süre ve ENCODE doğrulaması |
| `visuals` | `generate_logos_and_varlen.py` | Sequence logo ve değişken uzunluk deneyi |
| `visuals` | `run_ism_explainability.py` | In-silico mutagenesis |
| `visuals` | `plot_extended_results.py` | Karşılaştırma grafikleri |

Örnek olarak yalnızca bağımsız test deneyini yeniden çalıştırmak için:

```bash
python scripts/experiments/run_independent_benchmark.py
```

Eğitim ve benchmark komutları ilgili sonuçları yeniden üretir. Sunum için `python main.py` veya `streamlit run app.py` ile başlamak yeterlidir.

