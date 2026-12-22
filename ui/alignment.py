"""Sequence coordinates use the half-open intervals returned by discovery."""

from html import escape

import streamlit as st

from src.evaluation import interval_overlap


def matches_for(run):
    rows = []
    for sequence, prediction, truth in zip(
        run["sequences"], run["result"]["predictions"], run["true_intervals"]
    ):
        start = int(prediction["Predicted_Start"])
        end = int(prediction["Predicted_End"])
        hit = (start, end) if 0 <= start < end <= len(sequence) else None
        overlap = interval_overlap(*hit, *truth) if truth and hit else 0
        if not hit:
            status = "Tahmin yok"
        elif not truth:
            status = "Etiketsiz"
        elif hit == truth:
            status = "Tam eşleşme"
        elif overlap:
            status = "Kısmi eşleşme"
        else:
            status = "Örtüşme yok"
        rows.append((hit, truth, overlap, status))
    return rows


def summary(run, rows, correlation):
    result = run["result"]
    metrics = [("Ortak motif (konsensüs)", escape(result.get("Consensus_Motif") or "—"))]
    if rows[0][1]:
        exact = sum(hit == truth for hit, truth, _, _ in rows)
        common = sum(row[2] for row in rows)
        total = sum(
            region[1] - region[0] for row in rows for region in row[:2] if region
        )
        st.write(f"{len(rows)} dizinin **{exact}** tanesinde tahmin edilen bölge, gerçek motifle tam olarak eşleşti.")
        metrics.append(("Baz düzeyinde F1 · 0–1", f"{2 * common / total:.3f}"))
    else:
        st.write(f"{len(rows)} dizi incelendi. Bu dizilerde gerçek motif konumu etiketlenmediği için yalnızca tahminleri görebilirsin.")
    if correlation is not None:
        metrics.append(("Referansla benzerlik (r)", f"{correlation:.3f}"))
    cells = "".join(f"<div><small>{name}</small><strong>{value}</strong></div>" for name, value in metrics)
    st.html(f'<div class="summary">{cells}</div>')


def track(label, region, length, kind):
    bar = ""
    coordinates = "—"
    if region:
        start, end = region
        coordinates = f"[{start}, {end})"
        bar = f'<i style="left:{100*start/length}%;width:{100*(end-start)/length}%"></i>'
    return f'<div class="lane {kind}"><b>{label}</b><div>{bar}</div><code>{coordinates}</code></div>'


def sequence_map(sequence, row):
    hit, truth, overlap, status = row
    length = len(sequence)
    ticks = "".join(f"<span>{round(length*i/4)}</span>" for i in range(5))
    lanes = track("Tahmin", hit, length, "pred")
    if truth:
        lanes += track("Gerçek", truth, length, "truth")
    if hit and truth:
        delta = hit[0] - truth[0]
        if delta:
            offset = f"Tahmin {abs(delta)} baz daha {'sağda' if delta > 0 else 'solda'} başlıyor."
        else:
            offset = "Başlangıç konumu doğru."
        status = f"{status}. {offset} Gerçek motifin {truth[1]-truth[0]} bazından {overlap} tanesi tahminle örtüşüyor."
    elif hit:
        status = "Bu DNA için yöntemin önerdiği bölge turkuazla işaretli."
    else:
        status = "Yöntem bu DNA için bir motif konumu bildirmedi."
    st.markdown(f"**{status}**")
    st.caption("Turkuaz çizgi yöntemin tahmini, mor çizgi bilinen gerçek konum." if truth else "Bu dizide gerçek motif konumu bilinmiyor.")
    st.html(f'<div class="ruler">{ticks}</div>{lanes}')

    # Keep distant intervals visible without shrinking bases to fit the gap.
    regions = sorted(region for region in (hit, truth) if region)
    if not regions:
        return
    windows = []
    for start, end in regions:
        left, right = max(0, start - 4), min(length, end + 4)
        if windows and left <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(right, windows[-1][1]))
        else:
            windows.append((left, right))
    blocks = []
    for left, right in windows:
        tiles = []
        for i in range(left, right):
            predicted = hit and hit[0] <= i < hit[1]
            actual = truth and truth[0] <= i < truth[1]
            classes = ("upper " if predicted else "") + ("lower" if actual else "")
            tiles.append(f'<div class="{classes}"><small>{i}</small><b>{escape(sequence[i])}</b></div>')
        blocks.append(f'<div class="bases">{"".join(tiles)}</div>')
    st.html('<div class="windows">' + "".join(blocks) + '</div>')
    st.caption("Üst çizgi tahmini, alt çizgi gerçek motifi gösterir." if truth else "Üst çizgi tahmin edilen bölgeyi gösterir.")
    st.caption("Konumlar 0’dan başlar. Bitiş konumu aralığın dışındadır. DNA ileri yönde gösterilir.")


def select_sequence(run, rows):
    options = list(range(len(rows)))
    if rows[0][1]:
        categories = list(dict.fromkeys(row[3] for row in rows))
        filters, picker = st.columns([2, 3])
        category = filters.selectbox("Eşleşme filtresi", ["Tümü", *categories], key="match_filter")
        if category != "Tümü":
            options = [i for i in options if rows[i][3] == category]
    else:
        picker = st
    if st.session_state.get("selected_sequence") not in options:
        st.session_state.pop("selected_sequence", None)
    return picker.selectbox(
        "DNA dizisi", options, key="selected_sequence",
        format_func=lambda i: f"Dizi {i + 1} · {rows[i][3]} · {run['ids'][i]}",
    )


def consensus_alignment(comparison):
    if not comparison["defined"]:
        st.info("Profil benzerliği hesaplanamadı. Hizalama için en az %80 örtüşme gerekir.")
        return
    query = comparison["query_consensus_oriented"]
    reference = comparison["reference_consensus"]
    shift = comparison["best_shift"]
    query = "–" * max(0, shift) + query
    reference = "–" * max(0, -shift) + reference
    size = max(len(query), len(reference))
    columns = []
    for a, b in zip(query.ljust(size, "–"), reference.ljust(size, "–")):
        state = "gap" if "–" in (a, b) else "same" if a == b else "different"
        columns.append(f'<div class="{state}"><b>{escape(a)}</b><b>{escape(b)}</b></div>')
    st.html('<div class="pairs"><div><b>Keşif</b><b>JASPAR</b></div>' + "".join(columns) + "</div>")
    orientation = "ters tamamlayıcı" if comparison["best_orientation"] == "-" else "ileri"
    st.caption(f"Yeşil sütunlarda bazlar aynı, turuncu sütunlarda farklı. Yön {orientation} · Kayma {shift:+d} bp · Ortak uzunluk {comparison['overlap_length']} bp")
