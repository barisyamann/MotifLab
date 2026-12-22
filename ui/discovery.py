"""DNA input, motif discovery and result display."""

from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.classical.pwm import ppm_to_pwm, score_sequence_windows_vectorized
from src.config import PROJECT_ROOT, TRAINING_TF_PROFILES
from src.discovery import discover_motif
from src.dna_utils import integer_encode, reverse_complement
from src.evaluation import compare_ppms
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT
from src.jaspar_loader import JasparMotifProfile, load_jaspar_profile, ppm_to_consensus
from src.models.transformer import load_transformer_checkpoint
from src.visualization import plot_attention_heatmap, plot_position_scores, plot_sequence_logo

from ui.alignment import consensus_alignment, matches_for, select_sequence, sequence_map, summary
from ui.common import render_figure


TF_JASPAR = {
    **TRAINING_TF_PROFILES,
    "YY1": "MA0095.2",
    "GABPA": "MA0062.4",
    "ELF1": "MA0473.2",
    "EGR1": "MA0162.3",
    "ATF2": "MA1632.2",
    "FOXA1": "MA0148.5",
    "GATA1": "MA0035.5",
}
TF_WIDTH = {
    "MAX": 6, "CTCF": 15, "REST": 21,
    "YY1": 12, "GABPA": 10, "ELF1": 12, "EGR1": 14, "ATF2": 10,
    "FOXA1": 8, "GATA1": 7,
}
UNSEEN_TFS = set(TF_JASPAR) - set(TRAINING_TF_PROFILES)


def _load_profile_from_meme_collection(tf: str, jaspar_id: str, meme_text: str) -> JasparMotifProfile:
    match = re.search(
        r"^MOTIF " + re.escape(jaspar_id) + r"[^\n]*\n(letter-probability matrix:[^\n]*)\n",
        meme_text,
        re.M,
    )
    if match is None:
        raise ValueError(f"JASPAR profile {jaspar_id} ({tf}) not found in MEME collection.")
    header_line = match.group(1)
    width = int(re.search(r"w=\s*(\d+)", header_line).group(1))
    nsites_match = re.search(r"nsites=\s*(\d+)", header_line)
    nsites = float(nsites_match.group(1)) if nsites_match else 1000.0
    rows = [list(map(float, line.split())) for line in meme_text[match.end():].splitlines()[:width]]
    ppm = np.maximum(np.asarray(rows, dtype=np.float64).T, 1e-8)
    ppm /= ppm.sum(axis=0, keepdims=True)
    pfm = np.round(ppm * nsites)
    base_id, version = jaspar_id.split(".", 1) if "." in jaspar_id else (jaspar_id, "1")
    return JasparMotifProfile(
        jaspar_id=jaspar_id,
        base_id=base_id,
        version=version,
        tf_name=tf,
        organism="Homo sapiens",
        source_url=f"https://jaspar.elixir.no/matrix/{jaspar_id}/",
        pfm_url=f"https://jaspar.elixir.no/api/v1/matrix/{jaspar_id}.jaspar",
        motif_length=width,
        consensus=ppm_to_consensus(ppm),
        pfm=pfm,
        ppm=ppm,
        pseudocount=0.0,
    )


@st.cache_resource
def load_cached_v10_model():
    model, ckpt = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    model.eval()
    return model, ckpt


@st.cache_data
def load_cached_profiles():
    exp_jdir = PROJECT_ROOT / "data" / "encode_expanded" / "jaspar"
    meme_path = PROJECT_ROOT / "data" / "jaspar" / "JASPAR2024_CORE_vertebrates.meme"
    meme_text = None
    profiles = {}
    for tf, jid in TF_JASPAR.items():
        p_exp = exp_jdir / f"{jid}.jaspar"
        p_orig = PROJECT_ROOT / "data" / "jaspar" / f"{jid}.jaspar"
        if p_exp.exists() or p_orig.exists():
            profiles[tf] = load_jaspar_profile(p_exp if p_exp.exists() else p_orig)
        else:
            if meme_text is None:
                meme_text = meme_path.read_text(encoding="utf-8")
            profiles[tf] = _load_profile_from_meme_collection(tf, jid, meme_text)
    return profiles


@st.cache_data
def load_cached_datasets():
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset_test.csv")
    exp_enc = PROJECT_ROOT / "data" / "encode_expanded" / "encode_dataset.csv"
    enc_path = exp_enc if exp_enc.exists() else (PROJECT_ROOT / "data" / "encode" / "encode_dataset.csv")
    enc_df = pd.read_csv(enc_path)
    unseen_enc = PROJECT_ROOT / "data" / "encode_unseen_validation" / "encode_dataset.csv"
    if unseen_enc.exists():
        extra_df = pd.read_csv(unseen_enc)
        existing_tfs = set(enc_df["TF_Name"].unique())
        extra_df = extra_df[~extra_df["TF_Name"].isin(existing_tfs)].copy()
        if not extra_df.empty:
            seen_canonical = {min(s, reverse_complement(s)) for s in enc_df["Sequence"]}
            extra_df = extra_df[
                ~extra_df["Sequence"].map(lambda s: min(s, reverse_complement(s)) in seen_canonical)
            ].copy()
            if "Seen_In_Training" in enc_df.columns and "Seen_In_Training" not in extra_df.columns:
                extra_df["Seen_In_Training"] = False
            enc_df = pd.concat([enc_df, extra_df], ignore_index=True)
    return test_df, enc_df


def parse_input_sequences(raw_text: str) -> tuple[list[str], list[str]]:
    """Read one DNA sequence per line, or multiline FASTA records."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not lines:
        return [], []

    if lines[0].startswith(">"):
        ids = []
        sequences = []
        current_id = "SEQ_1"
        sequence_parts = []
        for line in lines:
            if line.startswith(">"):
                if sequence_parts:
                    sequences.append("".join(sequence_parts).upper())
                    ids.append(current_id)
                current_id = line[1:].strip() or f"SEQ_{len(ids)+1}"
                sequence_parts = []
            else:
                sequence_parts.append(line)
        if sequence_parts:
            sequences.append("".join(sequence_parts).upper())
            ids.append(current_id)
        return ids, sequences

    sequences = [line.upper() for line in lines]
    ids = [f"SEQ_{index+1:03d}" for index in range(len(sequences))]
    return ids, sequences


METHODS = {
    "M1": ("K-mer", "Tekrarlanan DNA pencerelerini sayar ve en sık aday motifi arar."),
    "M2": ("Referans PWM", "JASPAR'daki bilinen motif profilini kullanarak DNA'yı tarar."),
    "M3": ("Gibbs Sampling", "Rastgele başlangıçlardan ortak motif profilini olasılıksal olarak öğrenir."),
    "M4": ("Expectation-Maximization", "Olası konumları ağırlıklandırır ve motif profilini adım adım günceller."),
    "M5": ("Custom Transformer", "Eğitilmiş model DNA üzerindeki olası motif başlangıçlarını tahmin eder."),
    "M6a": ("Transformer + Gibbs (başlangıç)", "Transformer tahminleri Gibbs'in başlangıç konumlarını belirler."),
    "M6b": ("Transformer + Gibbs (rehberli)", "Transformer tahminleri başlangıcı ve Gibbs örnekleme skorlarını yönlendirir."),
    "M7": ("Adaptif Gibbs", "Transformer'ın güven değerine göre rehberlik ağırlığını değiştirir."),
}

SOURCE_LABELS = {
    "synthetic": "Sentetik test",
    "encode": "Gerçek ENCODE DNA",
    "custom": "Kendi DNA dizilerim / FASTA",
}


def method_label(method):
    name = METHODS[method][0] if method in METHODS else method
    return f"{method} · {name}" if method in METHODS else name


def show_logo(ppm, title):
    fig = plot_sequence_logo(ppm, title=title)
    fig.axes[0].set_xlabel("Motif pozisyonu (1 tabanlı)")
    fig.axes[0].set_ylabel("Bilgi içeriği (bit)")
    render_figure(fig)


def show_position_scores(run, index, interval):
    result = run["result"]
    seq = run["sequences"][index]
    priors = result["Transformer_Priors"]
    true_interval = run["true_intervals"][index]
    if priors is not None:
        fig = plot_position_scores(
            len(seq), priors["seg_probs"][index], priors["prior_probs"][index],
            pred_interval=interval, true_interval=true_interval, title="",
        )
        ax = fig.axes[0]
        handles, _ = ax.get_legend_handles_labels()
        labels = ["Bazın motif olasılığı", "Başlangıç olasılığı (normalize)"]
        if true_interval is not None:
            labels.append("Gerçek motif")
        if interval is not None:
            labels.append("Tahmin edilen motif")
        ax.legend(handles, labels, loc="upper right", fontsize=8)
        ax.set_ylabel("Olasılık / normalize skor")
    else:
        fig, ax = plt.subplots(figsize=(10, 3), dpi=150)
        ppm = result.get("PPM")
        if run["method"] == "M1":
            consensus = result["Consensus_Motif"]
            width = len(consensus)

            def score_kmers(sequence):
                return np.array([
                    sum(a == b for a, b in zip(sequence[i:i + width], consensus)) / width
                    for i in range(len(sequence) - width + 1)
                ])

            scores = score_kmers(seq)
            if run["both_strands"]:
                scores = np.maximum(scores, score_kmers(reverse_complement(seq))[::-1])
            ax.plot(scores, color="#176b87", label="K-mer eşleşme oranı")
            ax.set_ylabel("Eşleşme oranı")
        elif ppm is not None:
            pwm = ppm_to_pwm(ppm, result["Background_Probs"])
            scores = score_sequence_windows_vectorized(integer_encode(seq), pwm)
            if run["both_strands"]:
                rc = score_sequence_windows_vectorized(integer_encode(reverse_complement(seq)), pwm)[::-1]
                scores = np.maximum(scores, rc)
            ax.plot(scores, color="#176b87", label="PWM log-odds")
            ax.set_ylabel("PWM skoru")
        if true_interval is not None:
            ax.axvspan(*true_interval, alpha=0.2, color="#6854d4", label="Gerçek motif")
        if interval is not None:
            ax.axvspan(*interval, alpha=0.18, color="#008575", label="Tahmin edilen motif")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.2)
    ax.set_xlabel("DNA konumu (0 tabanlı bp)")
    render_figure(fig)


def show_discovery_result(run, profiles):
    result = run["result"]
    sequences = run["sequences"]
    predictions = pd.DataFrame(result["predictions"])
    ppm = result.get("PPM")
    reference = profiles[run["tf"]]
    comparison = None
    if ppm is not None and run["method"] != "M2":
        comparison = compare_ppms(ppm, reference.ppm)
    rows = matches_for(run)
    st.subheader("Grubun sonucu")
    st.markdown(f"**{run['tf']} · {method_label(run['method'])}** &nbsp; · &nbsp; {SOURCE_LABELS[run['source']]} · {len(rows)} dizi")
    summary(run, rows, comparison["pearson_r"] if comparison else None)

    with st.container(key="map"):
        st.subheader("Bir dizide yakından bak")
        index = select_sequence(run, rows)
        seq = sequences[index]
        interval = rows[index][0]
        sequence_map(seq, rows[index])
        prediction = result["predictions"][index]
        st.caption(f"Zincir {prediction['Strand']} · Yöntem skoru {prediction['Score']:.3f}")
        with st.expander("DNA dizisinin tamamı"):
            st.code(seq, language=None, wrap_lines=True)

    with st.expander("Ayrıntıları aç · motif profili, tüm tahminler ve grafikler"):
        st.caption(f"Grubun analiz süresi: {result['Runtime']:.3f} saniye")
        profiles_tab, table_tab, chart_tab = st.tabs(["Motif karşılaştırması", "Tüm diziler ve indirme", "Skorlar ve grafikler"])
        with profiles_tab:
            if comparison:
                consensus_alignment(comparison)
                st.caption("JASPAR r, hizalanan profillerin Pearson korelasyonudur.")
            if ppm is not None:
                left, right = st.columns(2)
                with left:
                    show_logo(ppm, "Elde edilen motif")
                with right:
                    show_logo(reference.ppm, f"JASPAR referansı · {run['tf']}")
                st.caption("Harf büyüklüğü, motifin ilgili pozisyonundaki nükleotid tercihinin bilgi içeriğini gösterir.")
                if run["method"] == "M2":
                    st.caption("M2, JASPAR referans profilini doğrudan kullanır.")
            else:
                st.info("Bu örneklerden bir motif profili oluşturulamadı.")


        with table_tab:
            predictions["Eşleşme"] = [row[3] for row in rows]
            extra = ["Eşleşme"]
            if rows[0][1]:
                predictions["Gerçek başlangıç"] = [row[1][0] for row in rows]
                predictions["Gerçek bitiş"] = [row[1][1] for row in rows]
                predictions["Ortak baz"] = [row[2] for row in rows]
                extra.extend(["Gerçek başlangıç", "Gerçek bitiş", "Ortak baz"])
            display = predictions.rename(columns={
                "Sequence_ID": "Dizi", "Predicted_Start": "Başlangıç", "Predicted_End": "Bitiş",
                "Predicted_Motif": "Motif", "Strand": "Zincir", "Score": "Skor",
            })
            st.dataframe(display[["Dizi", *extra, "Başlangıç", "Bitiş", "Motif", "Zincir", "Skor"]], hide_index=True, width="stretch")
            st.caption("Konumlar 0 tabanlıdır ve bitiş indeksi aralığa dahil edilmez. Skorun anlamı yönteme bağlıdır.")
            if run["method"] in {"M6a", "M6b", "M7"} and run["both_strands"]:
                st.caption("Eksi (−) zincirde motif, ileri DNA dizisindeki işaretli bölgenin ters tamamlayıcısıdır.")
            d1, d2 = st.columns(2)
            d1.download_button("Tahminleri CSV indir", predictions.to_csv(index=False), "motif_predictions.csv", "text/csv", on_click="ignore")
            if ppm is not None:
                matrix = "\n".join(" ".join(f"{value:.8f}" for value in col) for col in ppm.T)
                meme = f"MEME version 5\n\nALPHABET= ACGT\n\nMOTIF MotifLab\nletter-probability matrix: alength= 4 w= {ppm.shape[1]}\n{matrix}\n"
                d2.download_button("Motifi MEME formatında indir", meme, "motif.meme", "text/plain", on_click="ignore")


        with chart_tab:
            show_position_scores(run, index, interval)
            if result["Transformer_Priors"] is not None:
                st.caption("Mavi çizgi baz seviyesindeki motif olasılığıdır. Kesikli çizgi, başlangıç adaylarının en yüksek değerine göre ölçeklenmiş dağılımıdır.")
            else:
                st.caption("Grafikteki her nokta o başlangıç konumundaki DNA penceresinin skorunu gösterir.")

            if run["method"] == "M7":
                with st.expander("Adaptif rehberlik nasıl değişti?"):
                    confidence = result["Group_Confidence"]["group_confidence"]
                    st.metric("Grup güveni", f"{confidence:.2f}")
                    st.write(f"Beta (rehberlik ağırlığı): {result['Beta_Start']:.2f} → {result['Beta_End']:.2f}")
                    st.caption("Beta yükseldikçe Transformer tahminlerinin Gibbs örneklemesine etkisi artar.")

            if result.get("Convergence_History") is not None:
                with st.expander("Yakınsama grafiği"):
                    fig, ax = plt.subplots(figsize=(9, 3), dpi=150)
                    ax.plot(result["Convergence_History"], color="#168270", lw=1.6)
                    ax.set(xlabel="İterasyon", ylabel="Amaç fonksiyonu skoru")
                    ax.grid(alpha=0.25)
                    render_figure(fig)
                    st.caption("Amaç fonksiyonu, motif profilinin optimizasyon sürecindeki değişimini gösterir.")
            if result["Transformer_Priors"] is not None:
                with st.expander("Transformer attention haritası"):
                    if st.checkbox("Haritayı göster", key="show_attention"):
                        model, _ = load_cached_v10_model()
                        token = torch.from_numpy(integer_encode(seq)).unsqueeze(0).long()
                        with torch.no_grad():
                            out = model.forward_outputs(token, return_attention=True)
                        fig = plot_attention_heatmap(out["attentions"][-1][0].cpu().numpy(), pred_interval=interval, title="Katman 3 · Attention")
                        render_figure(fig)
                        st.caption("Yerel ve global attention başlıklarının ağırlıklarını gösterir. Biyolojik bağlanmanın doğrudan kanıtı değildir.")


def discovery_tab():
    profiles = load_cached_profiles()
    test_df, enc_df = load_cached_datasets()
    config, output = st.columns([1, 2.65], gap="medium")
    with config:
        with st.container(key="settings"):
            st.subheader("Hangi DNA incelensin?")
            source = st.selectbox("Veri seti", list(SOURCE_LABELS), format_func=SOURCE_LABELS.get, help="Sentetik testte gerçek motif konumu bilinir. ENCODE gerçek biyolojik DNA içerir.")
            options = list(TRAINING_TF_PROFILES) if source == "synthetic" else list(TF_WIDTH)
            st.write("Transkripsiyon faktörü (TF), DNA üzerinde belirli örüntülere bağlanarak genlerin ne zaman ve ne kadar çalıştığını düzenleyen bir proteindir.")
            tf = st.selectbox("Transkripsiyon faktörü (TF)", options)
            st.markdown(f"**{tf} proteininin tanıdığı DNA motifi**\n\n`{profiles[tf].consensus}`")
            st.caption("Bu örüntü, JASPAR profilinde her konumda en sık görülen DNA harfini gösterir. Gerçek bağlanma bölgelerinde bazı harfler değişebilir.")
            st.caption(f"JASPAR: {TF_JASPAR[tf]} · {TF_WIDTH[tf]} bp · " + ("Eğitimde görülmemiş TF" if tf in UNSEEN_TFS else "Eğitimde kullanılan TF"))
            custom_text = ""
            if source == "custom":
                examples = test_df[(test_df.TF_Name == "MAX") & test_df.Is_Positive].head(3).Sequence.tolist()
                custom_text = st.text_area("DNA veya FASTA", value="\n".join(examples), height=130, help="Her satıra bir DNA dizisi yazabilir veya FASTA kayıtlarını yapıştırabilirsin.")
                uploaded = st.file_uploader("FASTA dosyası yükle", type=["fa", "fasta", "fna", "txt"])
                if uploaded is not None:
                    custom_text = uploaded.getvalue().decode("utf-8", errors="replace")
                count = 24
            else:
                count = 24
            st.divider()
            method = st.selectbox("Yöntem seç", list(METHODS), index=6, format_func=method_label)
            st.caption(METHODS[method][1])
            with st.expander("Dizi sayısı, motif genişliği ve diğer ayarlar"):
                width = st.number_input("Aranan motifin uzunluğu (baz)", min_value=4, max_value=30, value=TF_WIDTH[tf], step=1, key=f"width_{tf}")
                if source != "custom":
                    count = st.number_input("İncelenecek dizi sayısı", min_value=4, max_value=60, value=24, step=2)
                both_strands = st.checkbox("İki DNA zincirini tara", value=source == "encode", key=f"strands_{source}")
                iterations = st.slider("Gibbs iterasyonu", 100, 1000, 300, step=100) if method in {"M3", "M6a", "M6b", "M7"} else 300
                beta = st.slider("Rehberlik ağırlığı (β)", 0.0, 2.0, 1.0, step=0.25) if method in {"M6b", "M7"} else (0.0 if method == "M6a" else 1.0)
            run_button = st.button("Motifi keşfet", type="primary", width="stretch")

    settings = (source, tf, method, int(width), count, custom_text, iterations, beta, both_strands)
    with output:
        if run_button:
            if source == "custom":
                ids, sequences = parse_input_sequences(custom_text)
                truth = [None] * len(sequences)
            else:
                frame = test_df[test_df.Is_Positive] if source == "synthetic" else enc_df
                group = frame[frame.TF_Name == tf].head(count)
                ids, sequences = group.Sequence_ID.tolist(), group.Sequence.tolist()
                truth = list(zip(group.Motif_Start.astype(int), group.Motif_End.astype(int))) if source == "synthetic" else [None] * len(sequences)
            try:
                with st.spinner("DNA dizileri analiz ediliyor…"):
                    model = load_cached_v10_model()[0] if method in {"M5", "M6a", "M6b", "M7"} else None
                    result = discover_motif(
                        method[:2], sequences, int(width), sequence_ids=ids,
                        reference_profile=profiles[tf], model=model,
                        iterations=iterations, beta=beta, both_strands=both_strands,
                    )
                st.session_state.discovery_run = {
                    "result": result, "ids": ids, "sequences": sequences,
                    "true_intervals": truth, "method": method, "tf": tf,
                    "source": source, "both_strands": both_strands, "settings": settings,
                }
                st.session_state.pop("selected_sequence", None)
                st.session_state.pop("match_filter", None)
            except ValueError as error:
                st.error(f"Analiz tamamlanamadı. DNA dizilerini ve motif genişliğini kontrol et. ({error})")
        if "discovery_run" in st.session_state:
            previous_run = st.session_state.discovery_run
            if previous_run["settings"] != settings:
                st.info("Ayarlar değişti. Yeni sonucu görmek için Motifi keşfet düğmesine bas.")
                return
            show_discovery_result(previous_run, profiles)
        else:
            st.subheader("Bu dizilerde hangi motif var?")
            if source == "synthetic":
                st.write("Bu örnekte motifin gerçek yeri biliniyor. Yöntemi çalıştırınca tahmini ve gerçek yeri aynı DNA üzerinde görebilirsin.")
            else:
                st.write("Yöntem seçtiğin DNA dizilerinde ortak bir örüntü arar. Her dizi için önerdiği bölgeyi haritada görebilirsin.")
            st.markdown("Başlamak için **Motifi keşfet** düğmesine bas.")
