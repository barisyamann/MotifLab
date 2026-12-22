"""Run the MotifLab interface with streamlit run app.py."""

from pathlib import Path

import streamlit as st

from ui.benchmarks import benchmark_tab
from ui.discovery import METHODS, discovery_tab


def methods_tab():
    st.subheader("MotifLab nasıl çalışır?")
    st.write("DNA dizilerinden transkripsiyon faktörü bağlanma örüntülerini keşfeder. Klasik algoritmalar motif profillerini öğrenir, Transformer konum olasılıkları üretir ve hibrit yöntem bu bilgiyi Gibbs Sampling'e aktarır.")
    for method, (name, description) in METHODS.items():
        st.markdown(f"**{method} · {name}** — {description}")
    st.subheader("Metrikler nasıl okunur?")
    st.markdown("""
- **F1:** Motif bazlarını doğru tespit etmenin dengeli ölçüsü. 1 en yüksek değerdir.
- **Tam başlangıç:** Doğru başlangıç konumunun birebir bulunduğu dizilerin oranı.
- **Yanlış pozitif:** Motifsiz dizilerde yanlış motif tespiti oranı. Düşük değer tercih edilir.
- **Pearson r:** Keşfedilen motif profili ile JASPAR referansının benzerliği.
- **Sequence logo:** Motif pozisyonlarında hangi bazların daha güçlü tercih edildiğini gösterir.
""")


def main():
    st.set_page_config(page_title="MotifLab | DNA motif keşfi", page_icon="🧬", layout="wide")
    st.html(Path(__file__).parent / "ui" / "style.css")
    st.html("""
        <div class="brand"><div><i></i><i></i><i></i></div>
        <strong>MotifLab</strong><span>DNA motif analizi</span></div>
    """)
    discovery, benchmark, methods = st.tabs(["Motif keşfi", "Deney sonuçları", "Yöntemler ve metrikler"])
    with discovery:
        discovery_tab()
    with benchmark:
        benchmark_tab()
    with methods:
        methods_tab()


if __name__ == "__main__":
    main()
