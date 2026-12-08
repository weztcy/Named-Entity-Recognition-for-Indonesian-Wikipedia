"""Streamlit application for Indonesian Wikipedia Named Entity Recognition."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ner_id.models import BaseNERModel  # noqa: E402
from src.ner_id.predict import predict_single_tokens  # noqa: E402


st.set_page_config(
    page_title="Indonesian Wikipedia NER | Interactive Inference",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRESET_CASES: dict[str, list[str]] = {
    "Minimal (UI Depok)": ["Universitas", "Indonesia", "berada", "di", "Depok", "."],
    "Nama Majemuk (Joko Widodo)": [
        "Presiden", "Joko", "Widodo", "mengunjungi", "Kementerian", "Perhubungan",
        "Republik", "Indonesia", "di", "Jakarta", "Pusat", ".",
    ],
    "Tanda Baca (Mohammad Hatta)": [
        "Mohammad", "Hatta", "lahir", "di", "Bukittinggi", ",",
        "Sumatera", "Barat", "pada", "tahun", "1902", ".",
    ],
    "Organisasi + Kurung (PT KAI)": [
        "PT", "Kereta", "Api", "Indonesia", "(", "Persero", ")",
        "beroperasi", "di", "Pulau", "Jawa", ".",
    ],
    "Tanpa Entitas (Hujan ringan)": [
        "Hujan", "ringan", "turun", "sepanjang", "sore", "hari",
        "di", "pinggir", "jalan", "raya", ".",
    ],
    "Token Kosong ([])": [],
}

ENTITY_STYLES: dict[str, tuple[str, str, str]] = {
    "PER": ("#1e3a8a", "#3b82f6", "#1d4ed8"),
    "ORG": ("#5c2810", "#ea580c", "#9a3412"),
    "LOC": ("#064e3b", "#16a34a", "#166534"),
}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_model_dir(eff_cfg: dict[str, Any], role: str) -> Path:
    key = "selected_model" if role == "selected" else "baseline_model"
    raw_dir = eff_cfg.get(key, {}).get("model_dir")
    if raw_dir:
        candidate = Path(raw_dir)
        if candidate.exists():
            return candidate
    local_dir = PROJECT_ROOT / "models" / role
    if local_dir.exists():
        return local_dir
    raise FileNotFoundError(f"Saved model directory not found for role={role} at {local_dir}")


@st.cache_resource(show_spinner="Memuat model NER tersimpan...")
def load_models() -> dict[str, BaseNERModel]:
    eff_cfg = _read_json(PROJECT_ROOT / "effective_config.json")
    sel_dir = _resolve_model_dir(eff_cfg, "selected")
    base_dir = _resolve_model_dir(eff_cfg, "baseline")
    return {
        "selected": BaseNERModel.load(sel_dir),
        "baseline": BaseNERModel.load(base_dir),
    }


@st.cache_data
def load_artifacts() -> dict[str, Any]:
    eff_cfg = _read_json(PROJECT_ROOT / "effective_config.json")
    final = _read_json(PROJECT_ROOT / "metrics" / "final.json")
    audit = _read_json(PROJECT_ROOT / "data_audit.json")
    selection = _read_json(PROJECT_ROOT / "training" / "selection.json")
    exp_path = PROJECT_ROOT / "training" / "experiments.csv"
    exp_df = pd.read_csv(exp_path) if exp_path.exists() else pd.DataFrame()
    return {
        "eff_cfg": eff_cfg,
        "final": final,
        "audit": audit,
        "selection": selection,
        "experiments": exp_df,
    }


def _render_highlighted_tokens(tokens: list[str], entities: list[dict[str, Any]]) -> str:
    if not tokens:
        return "<div style='padding:12px;border-radius:8px;border:1px solid #334155;color:#94a3b8;'>[] (0 token)</div>"

    ent_by_start: dict[int, dict[str, Any]] = {int(e["start_token"]): e for e in entities}
    parts: list[str] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        if idx in ent_by_start:
            ent = ent_by_start[idx]
            etype = str(ent["type"])
            bg, border, pill = ENTITY_STYLES.get(etype, ("#334155", "#64748b", "#475569"))
            span_text = html.escape(" ".join(tokens[ent["start_token"] : ent["end_token"]]))
            parts.append(
                f"<span style='display:inline-flex;align-items:center;gap:6px;background:{bg};"
                f"border:1px solid {border};border-radius:6px;padding:3px 8px;margin:2px 4px 2px 0;"
                f"color:#f8fafc;font-weight:500;'>"
                f"{span_text}"
                f"<span style='background:{pill};font-size:0.7rem;font-weight:700;"
                f"padding:1px 5px;border-radius:4px;letter-spacing:0.03em;'>{html.escape(etype)}</span>"
                f"</span>"
            )
            idx = max(int(ent["end_token"]), idx + 1)
        else:
            parts.append(
                f"<span style='margin:2px 5px 2px 0;color:#e2e8f0;'>{html.escape(tokens[idx])}</span>"
            )
            idx += 1

    inner = " ".join(parts)
    return (
        "<div style='padding:12px 14px;border-radius:8px;border:1px solid #2d333b;"
        "background:#11161f;line-height:2.1;font-size:0.98rem;'>"
        f"{inner}</div>"
    )


def _parse_tokens_input(raw_text: str, mode: str) -> tuple[list[str] | None, str | None]:
    if mode == "Teks Token (Dipisah Spasi)":
        stripped = raw_text.strip()
        if not stripped:
            return [], None
        return stripped.split(), None

    stripped = raw_text.strip()
    if not stripped:
        return None, "Masukan JSON tidak boleh kosong. Gunakan `[]` untuk menguji daftar token kosong."
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, f"Sintaks JSON tidak valid: {exc.msg}"

    if isinstance(parsed, dict):
        if "tokens" not in parsed:
            return None, "Objek JSON harus memiliki field wajib 'tokens'."
        tokens = parsed["tokens"]
    elif isinstance(parsed, list):
        tokens = parsed
    else:
        return None, f"Payload harus berupa JSON array atau objek dengan field 'tokens', bukan {type(parsed).__name__}."

    if not isinstance(tokens, list):
        return None, f"Field 'tokens' harus berupa list string, bukan {type(tokens).__name__}."
    for i, tok in enumerate(tokens):
        if not isinstance(tok, str) or not tok.strip():
            return None, f"Token pada indeks {i} harus berupa string non-kosong."
    return tokens, None


def render_inference_page(models: dict[str, BaseNERModel], artifacts: dict[str, Any]) -> None:
    st.title("Indonesian Wikipedia NER — Interactive Inference")
    st.caption("Deteksi entitas orang (PER), organisasi (ORG), dan lokasi (LOC) menggunakan model tersimpan dan aturan decoding BIO deterministik.")

    sel_model = models["selected"]
    base_model = models["baseline"]

    col_m, col_f = st.columns(2)
    model_choice = col_m.radio(
        "Pilih Model Tersimpan",
        [
            f"Model Terpilih ({sel_model.model_name})",
            f"Baseline ({base_model.model_name})",
        ],
    )
    input_mode = col_f.radio(
        "Format Masukan",
        ["JSON Tokens / Payload", "Teks Token (Dipisah Spasi)"],
        horizontal=True,
    )

    active_model = sel_model if model_choice.startswith("Model Terpilih") else base_model

    def _on_preset_change() -> None:
        preset_key = st.session_state["ner_preset"]
        toks = PRESET_CASES[preset_key]
        if st.session_state.get("ner_input_mode") == "Teks Token (Dipisah Spasi)":
            st.session_state["ner_raw_input"] = " ".join(toks)
        else:
            st.session_state["ner_raw_input"] = json.dumps(toks, ensure_ascii=False)

    if "ner_raw_input" not in st.session_state:
        st.session_state["ner_raw_input"] = json.dumps(PRESET_CASES["Minimal (UI Depok)"], ensure_ascii=False)
    st.session_state["ner_input_mode"] = input_mode

    st.selectbox(
        "Contoh Masukan Cepat",
        options=list(PRESET_CASES.keys()),
        index=0,
        key="ner_preset",
        on_change=_on_preset_change,
    )

    raw_input = st.text_area(
        "Masukkan Token atau Payload JSON",
        key="ner_raw_input",
        height=90,
        help='Masukkan JSON array ["Universitas", "Indonesia", ...] atau {"tokens": [...]} atau teks dipisah spasi.',
    )

    st.button("Jalankan Prediksi NER", type="primary")

    st.subheader("Hasil Deteksi Entitas")
    tokens, err = _parse_tokens_input(raw_input, input_mode)
    if err:
        st.error(err)
        return

    assert tokens is not None
    res = predict_single_tokens(active_model, tokens)

    st.markdown(_render_highlighted_tokens(res["tokens"], res["entities"]), unsafe_allow_html=True)

    c1, c2, c3 = st.columns([2, 1, 1])
    c1.markdown(f"**Model Aktif:** `{res['model_name']}`")
    c2.metric("Jumlah Token", str(len(res["tokens"])))
    c3.metric("Entitas Terdeteksi", str(len(res["entities"])))

    left_tbl, right_tbl = st.columns(2)
    with left_tbl:
        st.markdown("**Daftar Rentang Entitas (`entities`)**")
        if res["entities"]:
            ent_df = pd.DataFrame(
                [
                    {
                        "start_token": int(e["start_token"]),
                        "end_token": int(e["end_token"]),
                        "type": e["type"],
                        "text": e["text"],
                    }
                    for e in res["entities"]
                ]
            )
            st.dataframe(ent_df, use_container_width=True, hide_index=True)
        else:
            st.info("Tidak ada entitas terdeteksi.")

    with right_tbl:
        st.markdown("**Tag BIO per Token (`tags`)**")
        if res["tokens"]:
            tag_df = pd.DataFrame(
                [
                    {"index": idx, "token": tok, "tag": tag}
                    for idx, (tok, tag) in enumerate(zip(res["tokens"], res["tags"]))
                ]
            )
            st.dataframe(tag_df, use_container_width=True, hide_index=True)
        else:
            st.info("Daftar token kosong (`[]`).")

    st.markdown("**Keluaran JSON (Kontrak Inferensi)**")
    st.json(res)


def render_evaluation_page(artifacts: dict[str, Any]) -> None:
    st.title("Evaluasi Model & Perbandingan Eksperimen")
    st.caption(
        "Pemilihan kandidat dilakukan pada split validation tersaring, "
        "sedangkan evaluasi akhir dijalankan pada split test setelah konfigurasi dikunci."
    )

    final = artifacts["final"]
    selection = artifacts["selection"]
    exp_df = artifacts["experiments"]

    test_eval = final.get("test_evaluation", {})
    sel_t = test_eval.get("selected", {})
    base_t = test_eval.get("baseline", {})
    delta = final.get("performance_delta_selected_minus_baseline", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Test Micro-F1 (Terpilih)",
        f"{float(sel_t.get('micro', {}).get('f1', 0.0)):.4f}",
        delta=f"{float(delta.get('micro_f1', 0.0)):+.4f} vs baseline",
    )
    m2.metric("Test Micro-Precision", f"{float(sel_t.get('micro', {}).get('precision', 0.0)):.4f}")
    m3.metric("Test Micro-Recall", f"{float(sel_t.get('micro', {}).get('recall', 0.0)):.4f}")
    m4.metric("Test Micro-F1 (Baseline)", f"{float(base_t.get('micro', {}).get('f1', 0.0)):.4f}")

    st.subheader("1. Eksperimen Pelatihan (Split Validation Tersaring)")
    split_sizes = final.get("split_sizes", {})
    st.caption(
        f"Seluruh kandidat dilatih pada {int(split_sizes.get('train', 11979)):,} urutan train "
        f"dan dievaluasi pada {int(split_sizes.get('validation', 6989)):,} urutan validation."
    )
    if not exp_df.empty:
        disp_exp = pd.DataFrame(
            {
                "Model": exp_df["model_name"],
                "Tipe": exp_df["model_type"],
                "Dur(s)": exp_df["duration_seconds"].map(lambda v: f"{float(v):.2f}"),
                "Micro P": exp_df["val_micro_precision"].map(lambda v: f"{float(v):.4f}"),
                "Micro R": exp_df["val_micro_recall"].map(lambda v: f"{float(v):.4f}"),
                "Micro F1": exp_df["val_micro_f1"].map(lambda v: f"{float(v):.4f}"),
                "PER F1": exp_df["val_per_f1"].map(lambda v: f"{float(v):.4f}"),
                "ORG F1": exp_df["val_org_f1"].map(lambda v: f"{float(v):.4f}"),
                "LOC F1": exp_df["val_loc_f1"].map(lambda v: f"{float(v):.4f}"),
                "Status": exp_df["status"],
            }
        )
        st.dataframe(disp_exp, use_container_width=True, hide_index=True)

    st.info(selection.get("rationale", ""))

    st.subheader("2. Evaluasi Akhir Strict IOB2 (Split Test Resmi)")
    final_rows = []
    for role_lbl, item in [("Baseline", base_t), ("Model Terpilih", sel_t)]:
        micro = item.get("micro", {})
        pt = item.get("per_type", {})
        final_rows.append(
            {
                "Peran": role_lbl,
                "Model": item.get("model_name", ""),
                "Urutan": int(item.get("num_examples", 10000)),
                "Micro P": f"{float(micro.get('precision', 0.0)):.4f}",
                "Micro R": f"{float(micro.get('recall', 0.0)):.4f}",
                "Micro F1": f"{float(micro.get('f1', 0.0)):.4f}",
                "PER F1": f"{float(pt.get('PER', {}).get('f1', 0.0)):.4f}",
                "ORG F1": f"{float(pt.get('ORG', {}).get('f1', 0.0)):.4f}",
                "LOC F1": f"{float(pt.get('LOC', {}).get('f1', 0.0)):.4f}",
                "Token Acc": f"{float(item.get('token_accuracy', 0.0)):.4f}",
            }
        )
    st.dataframe(pd.DataFrame(final_rows), use_container_width=True, hide_index=True)

    st.subheader("3. Performa Berdasarkan Panjang Rentang Entitas (Test)")
    span_len = sel_t.get("by_span_length", {})
    len_rows = []
    for key, label in [("single_token", "Entitas 1 Token"), ("multi_token", "Entitas ≥ 2 Token")]:
        d = span_len.get(key, {})
        len_rows.append(
            {
                "Kelompok Panjang": label,
                "Dukungan": int(d.get("support", 0)),
                "Prediksi": int(d.get("predicted_count", 0)),
                "TP": int(d.get("tp", 0)),
                "Precision": f"{float(d.get('precision', 0.0)):.4f}",
                "Recall": f"{float(d.get('recall', 0.0)):.4f}",
                "F1": f"{float(d.get('f1', 0.0)):.4f}",
            }
        )
    st.dataframe(pd.DataFrame(len_rows), use_container_width=True, hide_index=True)

    st.subheader("4. Visualisasi Metrik & Kesalahan Test")
    fig3 = PROJECT_ROOT / "figures" / "03_entity_metrics.png"
    fig4 = PROJECT_ROOT / "figures" / "04_entity_errors.png"
    if fig3.exists():
        st.image(str(fig3), caption="Metrik Precision, Recall, dan F1 per Tipe Entitas pada Test", use_container_width=True)
    if fig4.exists():
        st.image(str(fig4), caption="Kategori Kesalahan Rentang & Tipe pada Test (Pencocokan 1-ke-1)", use_container_width=True)


def render_audit_page(artifacts: dict[str, Any]) -> None:
    st.title("Audit Dataset, Pembagian Data & Contoh Kualitatif")
    st.caption(
        "Audit kualitas data WikiAnn konfigurasi `id`, penghapusan kebocoran antar-split, "
        "deduplikasi, dan inspeksi kesalahan."
    )

    audit = artifacts["audit"]
    final = artifacts["final"]
    dc = audit.get("dataset_contract", {})
    raw_stats = audit.get("raw_split_stats", {})
    fin_stats = audit.get("final_split_stats", {})
    ov = audit.get("raw_cross_split_overlaps", {})
    fs = audit.get("filtering_summary", {})

    st.markdown(
        f"- **Sumber:** `{dc.get('repo', 'unimelb-nlp/wikiann')}` "
        f"(konfigurasi `{dc.get('config', 'id')}`, revisi `{dc.get('revision', '')}`)\n"
        f"- **Split ID:** `{audit.get('split_id', '')}` | **Seed:** `{audit.get('seed', 42)}`"
    )

    st.subheader("1. Ringkasan Ukuran Sebelum & Sesudah Penyaringan")
    rows = []
    for sp in ("train", "validation", "test"):
        rs = raw_stats.get(sp, {})
        fns = fin_stats.get(sp, {})
        es = fns.get("entity_support", {})
        rows.append(
            {
                "Split": sp,
                "Urutan Awal": int(rs.get("num_sequences", 0)),
                "Urutan Akhir": int(fns.get("num_sequences", 0)),
                "Token Akhir": int(fns.get("num_tokens", 0)),
                "PER (Akhir)": int(es.get("PER", 0)),
                "ORG (Akhir)": int(es.get("ORG", 0)),
                "LOC (Akhir)": int(es.get("LOC", 0)),
                "Tanpa Entitas": int(fns.get("no_entity_sequences", 0)),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("**Temuan Kebocoran & Konflik Data Awal:**")
    val_ov = int(fs.get("validation_excluded_test_overlap", 3011))
    tr_ov = int(fs.get("train_excluded_test_overlap", 6126)) + int(fs.get("train_excluded_validation_overlap", 1143))
    st.markdown(
        f"- Irisan unik `train & test` : **{int(ov.get('unique_train_test_overlap', 1341)):,}** urutan; "
        f"`validation & test` : **{int(ov.get('unique_validation_test_overlap', 833)):,}** urutan.\n"
        f"- Baris dikeluarkan karena overlap: **{val_ov:,}** (validation), **{tr_ov:,}** (train).\n"
        f"- Duplikat train identik dikeluarkan: **{int(fs.get('train_duplicate_same_tags_excluded', 750)):,}** baris; "
        f"kelompok konflik internal train dikeluarkan: **{int(fs.get('train_conflict_groups_excluded', 1))}** "
        f"({int(fs.get('train_conflict_rows_excluded', 2))} baris)."
    )

    st.subheader("2. Grafik Audit Dataset")
    gc1, gc2 = st.columns(2)
    fig1 = PROJECT_ROOT / "figures" / "01_entity_type_counts.png"
    fig2 = PROJECT_ROOT / "figures" / "02_entity_lengths.png"
    with gc1:
        if fig1.exists():
            st.image(str(fig1), caption="Dukungan Entitas per Split Tersaring", use_container_width=True)
    with gc2:
        if fig2.exists():
            st.image(str(fig2), caption="Distribusi Panjang Entitas Menurut Tipe", use_container_width=True)

    st.subheader("3. Contoh Kualitatif Prediksi vs Referensi (Test)")
    qual = final.get("qualitative_examples", {}).get("examples", {})
    display_order = [
        ("Entitas 1 Token — Berhasil", "single_token_success"),
        ("Entitas 1 Token — Gagal", "single_token_failure"),
        ("Entitas Multi-Token — Berhasil", "multi_token_success"),
        ("Entitas Multi-Token — Gagal", "multi_token_failure"),
        ("Entitas Berdekatan", "adjacent_entities"),
    ]
    for title, key in display_order:
        ex = qual.get(key)
        if not ex:
            continue
        toks_str = " ".join(ex.get("tokens", []))
        ref_pairs = [(e["type"], e["text"]) for e in ex.get("target_entities", [])]
        sel_pairs = [(e["type"], e["text"]) for e in ex.get("selected_pred_entities", [])]
        base_pairs = [(e["type"], e["text"]) for e in ex.get("baseline_pred_entities", [])]
        st.markdown(f"**{title} (`{ex['example_id']}`)**")
        st.markdown(f"Teks: `{toks_str}`")
        st.markdown(f"Referensi: `{ref_pairs}` | Terpilih: `{sel_pairs}` | Baseline: `{base_pairs}`")


def main() -> None:
    models = load_models()
    artifacts = load_artifacts()

    st.sidebar.title("Navigasi Proyek")
    page = st.sidebar.radio(
        "Halaman",
        options=[
            "Inference",
            "Evaluation & Models",
            "Data Audit & Error Cases",
        ],
    )
    st.sidebar.divider()
    st.sidebar.markdown("**Direktori Output:** `./`")
    st.sidebar.markdown(
        "**Legenda Entitas:**\n"
        "- `PER` : Orang\n"
        "- `ORG` : Organisasi\n"
        "- `LOC` : Lokasi"
    )

    if page == "Inference":
        render_inference_page(models, artifacts)
    elif page == "Evaluation & Models":
        render_evaluation_page(artifacts)
    else:
        render_audit_page(artifacts)


if __name__ == "__main__":
    main()
