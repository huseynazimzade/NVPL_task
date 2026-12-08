"""Streamlit UI for Smart Feedback Analyzer (Azerbaijani interface)."""

from __future__ import annotations

import json
import os

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from app.analyzer import DEFAULT_MODEL, FeedbackAnalyzer, MissingAPIKeyError
from app.schemas import ALLOWED_TOPICS, BatchAnalysisOutput, ReviewAnalysis
from app.utils import (
    MAX_BATCH_SIZE,
    MAX_REVIEW_LENGTH,
    parse_reviews_csv,
    validate_batch_reviews,
)

load_dotenv(override=False)

st.set_page_config(
    page_title="Smart Feedback Analyzer",
    page_icon="💬",
    layout="wide",
)

_TONE_STYLES: dict[str, tuple[str, str, str]] = {
    "Positive": ("Müsbət (Positive)", "#166534", "#dcfce7"),
    "Neutral": ("Neytral (Neutral)", "#92400e", "#fef3c7"),
    "Negative": ("Mənfi (Negative)", "#991b1b", "#fee2e2"),
}


def _render_tone_badge(tone: str | None) -> None:
    if tone is None:
        st.markdown(
            "<span style='background:#e5e7eb;color:#374151;padding:6px 14px;"
            "border-radius:999px;font-weight:600;'>Naməlum</span>",
            unsafe_allow_html=True,
        )
        return
    label, text_color, bg_color = _TONE_STYLES.get(
        tone, (tone, "#374151", "#e5e7eb")
    )
    st.markdown(
        f"<span style='background:{bg_color};color:{text_color};padding:6px 14px;"
        f"border-radius:999px;font-weight:700;font-size:0.95rem;'>{label}</span>",
        unsafe_allow_html=True,
    )


def _render_single_result(result: ReviewAnalysis) -> None:
    if result.error:
        st.error(f"Analiz zamanı xəta baş verdi: {result.error}")

    if result.needs_review:
        st.warning(
            "Diqqət: Modelin etibarlılıq dərəcəsi aşağıdır (< 60%) və ya xəta var. "
            "Bu rəyin əl ilə yoxlanılması tövsiyə olunur (`needs_review: true`)."
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.caption("Ton (Sentiment)")
        _render_tone_badge(result.tone)
    with col2:
        st.caption("Sarkazm / İroniya")
        if result.sarcasm_detected:
            st.markdown("**Bəli** — Sarkazm aşkarlandı")
        else:
            st.markdown("**Xeyr**")
    with col3:
        st.caption("Etibarlılıq (Confidence)")
        st.metric(label="Etibarlılıq", value=f"{result.confidence:.0%}", label_visibility="collapsed")
        st.progress(min(max(result.confidence, 0.0), 1.0))

    st.markdown("**Aşkarlanan mövzular:**")
    if result.topics:
        pills = " ".join(
            f"<span style='background:#eff6ff;color:#1d4ed8;border:1px solid #bfdbfe;"
            f"padding:4px 10px;border-radius:8px;margin-right:6px;font-size:0.88rem;'>"
            f"{topic}</span>"
            for topic in result.topics
        )
        st.markdown(pills, unsafe_allow_html=True)
    else:
        st.info("Müəyyən edilmiş mövzulardan (qiymət, xidmət, keyfiyyət, çatdırılma) heç biri uyğun gəlmədi.")

    if result.cached:
        st.caption("Nəticə keşdən (cache) oxundu.")

    with st.expander("Xam JSON nəticəsi"):
        st.json(result.model_dump())


def _render_batch_result(batch: BatchAnalysisOutput) -> None:
    stats = batch.statistics

    st.subheader("Ümumi Statistika")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Ümumi rəy", stats.total_reviews)
    m2.metric("Müsbət", f"{stats.tone_percentages.get('Positive', 0.0)}%")
    m3.metric("Neytral", f"{stats.tone_percentages.get('Neutral', 0.0)}%")
    m4.metric("Mənfi", f"{stats.tone_percentages.get('Negative', 0.0)}%")
    m5.metric("Sarkazm", stats.sarcasm_count)

    if stats.needs_review_count > 0:
        st.warning(
            f"{stats.needs_review_count} rəy aşağı etibarlılıq (< 60%) və ya xəta səbəbindən "
            "əl ilə yoxlama tələb edir."
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Ton paylanması (%)**")
        tone_df = pd.DataFrame(
            [
                {
                    "Ton": tone,
                    "Say": stats.tone_counts.get(tone, 0),
                    "Faiz": stats.tone_percentages.get(tone, 0.0),
                }
                for tone in ("Positive", "Neutral", "Negative")
            ]
        )
        tone_chart = (
            alt.Chart(tone_df)
            .mark_arc(innerRadius=45)
            .encode(
                theta=alt.Theta(field="Say", type="quantitative"),
                color=alt.Color(
                    field="Ton",
                    type="nominal",
                    scale=alt.Scale(
                        domain=["Positive", "Neutral", "Negative"],
                        range=["#16a34a", "#f59e0b", "#dc2626"],
                    ),
                ),
                tooltip=["Ton", "Say", "Faiz"],
            )
            .properties(height=280)
        )
        st.altair_chart(tone_chart, use_container_width=True)

    with c2:
        st.markdown("**Mövzular üzrə say**")
        topic_df = pd.DataFrame(
            [
                {"Mövzu": topic, "Say": stats.topic_counts.get(topic, 0)}
                for topic in ALLOWED_TOPICS
            ]
        )
        topic_chart = (
            alt.Chart(topic_df)
            .mark_bar(color="#2563eb", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Mövzu:N", sort=list(ALLOWED_TOPICS)),
                y=alt.Y("Say:Q", axis=alt.Axis(tickMinStep=1)),
                tooltip=["Mövzu", "Say"],
            )
            .properties(height=280)
        )
        st.altair_chart(topic_chart, use_container_width=True)

    st.subheader("Nəticələr cədvəli")
    table_rows = [
        {
            "Rəy": item.review_text,
            "Ton": item.tone or "-",
            "Mövzular": ", ".join(item.topics) if item.topics else "—",
            "Sarkazm": "Bəli" if item.sarcasm_detected else "Xeyr",
            "Etibarlılıq": round(item.confidence, 2),
            "Yoxlama tələbi": "Bəli" if item.needs_review else "Xeyr",
            "Xəta": item.error or "",
        }
        for item in batch.results
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    json_payload = json.dumps(batch.model_dump(), ensure_ascii=False, indent=2)
    st.download_button(
        label="Nəticələri JSON kimi yüklə",
        data=json_payload,
        file_name="feedback_analysis.json",
        mime="application/json",
    )


def main() -> None:
    st.title("Smart Feedback Analyzer")
    st.caption(
        "Azərbaycan dili başda olmaqla müştəri rəylərinin tonunu, mövzularını "
        "və sarkazmını avtomatik analiz edən alət."
    )

    with st.sidebar:
        st.header("Sistem Məlumatı")
        active_model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
        has_key = bool(
            os.getenv("GEMINI_API_KEY", "").strip()
            and os.getenv("GEMINI_API_KEY", "").strip() != "your_key_here"
        )
        st.write(f"**Model:** `{active_model}`")
        st.write(
            "**API açarı:** "
            + ("Konfiqurasiya olunub" if has_key else "Tapılmadı (`.env` yoxlayın)")
        )
        st.markdown("**Mövzular:**")
        st.write(", ".join(ALLOWED_TOPICS))
        st.markdown("**Təhlükəsizlik limitləri:**")
        st.write(f"- Maksimum rəy uzunluğu: {MAX_REVIEW_LENGTH} simvol")
        st.write(f"- Maksimum toplu say: {MAX_BATCH_SIZE} rəy")

    tab_single, tab_batch = st.tabs(["Tək rəy analizi", "Toplu analiz (Batch)"])

    with tab_single:
        sample_options = {
            "— Nümunə seçin (istəyə bağlı) —": "",
            "Qarışıq rəy": "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.",
            "Sarkastik rəy": "Əla, sifarişim cəmi 3 həftəyə gəldi, bu sürət rekorddur!",
            "Müsbət rəy": "Qiyməti çox münasibdir, kuryer də vaxtında gətirdi.",
            "Mənfi rəy": "Operator kobud danışdı, məhsul isə qırıq gəldi.",
        }
        selected_sample = st.selectbox(
            "Hazır nümunə",
            options=list(sample_options.keys()),
        )
        review_input = st.text_area(
            "Müştəri rəyi",
            value=sample_options[selected_sample],
            max_chars=MAX_REVIEW_LENGTH,
            height=130,
            placeholder="Müştəri rəyini buraya daxil edin...",
        )
        if st.button("Analiz et", type="primary", key="analyze_single_btn"):
            try:
                analyzer = FeedbackAnalyzer()
                with st.spinner("Rəy analiz edilir..."):
                    result = analyzer.analyze_review(review_input)
                _render_single_result(result)
            except MissingAPIKeyError as exc:
                st.error(str(exc))
            except ValueError as exc:
                st.warning(str(exc))

    with tab_batch:
        input_mode = st.radio(
            "Daxiletmə üsulu",
            options=["Mətn sahəsi (hər sətirdə bir rəy)", "CSV faylı yüklə"],
            horizontal=True,
        )

        reviews_to_analyze: list[str] | None = None
        if input_mode == "Mətn sahəsi (hər sətirdə bir rəy)":
            default_lines = (
                "Məhsulun keyfiyyəti əladır, kuryer də vaxtında gətirdi.\n"
                "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.\n"
                "Əla, sifarişim cəmi 3 həftəyə gəldi!\n"
                "Qiymətlər baha olsa da, xidmət yaxşı idi."
            )
            batch_text = st.text_area(
                "Rəylər (hər sətirdə bir rəy)",
                value=default_lines,
                height=180,
            )
            if st.button("Toplu analizi başlat", type="primary", key="analyze_lines_btn"):
                try:
                    reviews_to_analyze = validate_batch_reviews(batch_text.splitlines())
                except ValueError as exc:
                    st.warning(str(exc))
        else:
            uploaded_file = st.file_uploader(
                "CSV faylı seçin (`review_text` və ya `review` sütunu ilə)",
                type=["csv"],
            )
            if st.button("CSV-ni analiz et", type="primary", key="analyze_csv_btn"):
                if uploaded_file is None:
                    st.warning("Zəhmət olmasa əvvəlcə CSV faylı seçin.")
                else:
                    try:
                        reviews_to_analyze = parse_reviews_csv(
                            uploaded_file.getvalue(),
                            filename=uploaded_file.name,
                        )
                    except ValueError as exc:
                        st.warning(str(exc))

        if reviews_to_analyze is not None:
            try:
                analyzer = FeedbackAnalyzer()
                progress_bar = st.progress(0.0, text="Analiz başlayır...")

                def _on_progress(current: int, total: int) -> None:
                    progress_bar.progress(
                        current / total,
                        text=f"Analiz edilir: {current}/{total}",
                    )

                batch_output = analyzer.analyze_batch(
                    reviews_to_analyze,
                    on_progress=_on_progress,
                )
                progress_bar.empty()
                _render_batch_result(batch_output)
            except MissingAPIKeyError as exc:
                st.error(str(exc))
            except ValueError as exc:
                st.warning(str(exc))


if __name__ == "__main__":
    main()
