"""Recorded experiment results shown in Streamlit."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT
from ui.common import render_figure


def read_result(relative_path):
    path = PROJECT_ROOT / relative_path
    return pd.read_csv(path) if path.exists() else None


def show_table(relative_path, title):
    frame = read_result(relative_path)
    if frame is not None:
        st.subheader(title)
        st.dataframe(frame, hide_index=True, width="stretch")


def show_image(relative_path, caption):
    path = PROJECT_ROOT / relative_path
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def benchmark_tab():
    st.subheader("Deney sonuçlarını karşılaştır")
    st.caption("Kayıtlı deney çıktıları. Canlı motif keşfi sonuçları ayrı olarak Motif keşfi sekmesinde gösterilir.")
    section = st.selectbox("Deney seç", [
        "Bağımsız motif tespiti", "Sentetik motif keşfi", "Gerçek ENCODE", "Yeni TF genellemesi", "CNN ve Transformer", "Dayanıklılık ve yakınsama",
    ])
    if section == "Bağımsız motif tespiti":
        frame = read_result("results/independent_benchmark/summary.csv")
        external = read_result("results/meme_baseline/external_benchmark.csv")
        st.write("Motif profilleri eğitim verisinden çıkarıldı, eşikler validation verisinde belirlendi ve ayrı test dizileri tarandı.")
        if frame is not None:
            if external is not None:
                ext = external[external.Dataset == "Independent_synthetic"].groupby("Method", as_index=False)[["Base_F1", "Exact_Start", "Negative_FP"]].mean()
                frame = pd.concat([frame, ext], ignore_index=True)
            metric = st.radio("Metrik", ["Base_F1", "Exact_Start", "Negative_FP"], horizontal=True, format_func={"Base_F1": "F1 (yüksek iyi)", "Exact_Start": "Tam başlangıç (yüksek iyi)", "Negative_FP": "Yanlış pozitif (düşük iyi)"}.get)
            names = {
                "M1_Kmer": "M1 K-mer", "M2_Reference_PWM": "M2 Referans PWM",
                "M3_Gibbs": "M3 Gibbs", "M4_EM": "M4 EM",
                "M5_Transformer": "M5 Transformer", "M6a_InitOnly": "M6a Başlangıç",
                "M6b_Guided": "M6b Rehberli Gibbs", "M7_Adaptive": "M7 Adaptif Gibbs",
            }
            frame["Method"] = frame.Method.replace(names)
            chart = frame[["Method", metric]].dropna().sort_values(metric, ascending=metric == "Negative_FP")
            fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
            colors = ["#157a6e" if name.startswith(("M6", "M7")) else "#8296ac" for name in chart.Method]
            bars = ax.barh(chart.Method, chart[metric], color=colors)
            ax.invert_yaxis()
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
            ax.set_xlim(0, 1.1)
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
            render_figure(fig)
            table = frame[["Method", "Base_F1", "Exact_Start", "Negative_FP"]].rename(columns={
                "Method": "Yöntem", "Base_F1": "F1", "Exact_Start": "Tam başlangıç", "Negative_FP": "Yanlış pozitif",
            })
            st.dataframe(table, column_config={
                "F1": st.column_config.NumberColumn(format="%.3f"),
                "Tam başlangıç": st.column_config.NumberColumn(format="percent"),
                "Yanlış pozitif": st.column_config.NumberColumn(format="percent"),
            }, hide_index=True, width="stretch")
        with st.expander("Bootstrap güven aralıkları ve ayrıntılar"):
            show_table("results/independent_benchmark/paired_bootstrap.csv", "Eşli bootstrap (2.000 örnekleme)")
            show_image("results/extended_plots/independent_detection.png", "Bağımsız test karşılaştırması")
    elif section == "Sentetik motif keşfi":
        st.write("360 pozitif DNA dizisi ile ortak motif keşfi. Gerçek motif başlangıçları üretim sırasında bilinir.")
        show_image("results/final_benchmark/plots/synthetic_test_comparison.png", "M1–M6 karşılaştırması")
        show_table("results/final_benchmark/benchmark1_synthetic_test_positives.csv", "Sentetik test metrikleri")
    elif section == "Gerçek ENCODE":
        st.write("1.900 ChIP-seq bölgesinde motif profilinin JASPAR ile benzerliği ve peak summit yakınlığı ölçülür.")
        show_image("results/extended_plots/encode_external_comparison.png", "8 TF üzerinde M6/M7, MEME ve STREME")
        show_table("results/m7_benchmark/m7_encode_8tf.csv", "ENCODE sonuçları")
        with st.expander("Harici araçlar ve önceki 5-TF deneyi"):
            show_table("results/meme_baseline/external_benchmark.csv", "MEME ve STREME")
            show_table("results/encode_expanded/encode_expanded_benchmark.csv", "1.300 bölge, 5 TF")
            show_image("results/encode_expanded/plots/encode_5tf_sequence_logos.png", "Sequence logo karşılaştırması")
            show_image("results/encode_expanded/plots/encode_5tf_comparison.png", "Önceki ENCODE deneyi")
    elif section == "Yeni TF genellemesi":
        st.write("Eğitimde görülmemiş TF'lerde modelin genellemesi sınırlıdır. FOXA1 ve GATA1 verilerinde EM daha yüksek profil benzerliği elde etmiştir.")
        show_image("results/extended_plots/heldout_tf_transfer.png", "Sentetik yeni TF deneyi")
        show_table("results/m7_heldout_tf/summary.csv", "Yeni TF sentetik sonuçları")
        show_table("results/encode_unseen_validation/summary.csv", "FOXA1 ve GATA1 gerçek ENCODE sonuçları")
    elif section == "CNN ve Transformer":
        st.write("Yaklaşık 452 bin parametreli iki model aynı 30 bin eğitim dizisi kullanılarak karşılaştırıldı.")
        frame = read_result("results/transformer_v6_v10/capacity_matched_comparison.csv")
        if frame is not None:
            st.bar_chart(frame.pivot(index="Eval_Set", columns="Model", values="F1"))
            st.dataframe(frame.drop(columns=["Dataset_Hash"], errors="ignore"), hide_index=True, width="stretch")
    else:
        show_image("results/final_benchmark/plots/mutation_robustness_curves.png", "Motif mutasyonu %0–30")
        show_image("results/audit/plots/audit_convergence_sweeps.png", "Gibbs yakınsama karşılaştırması")
        show_image("results/audit/plots/audit_variable_length.png", "DNA uzunluğu 64–512 bp")
