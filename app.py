"""MyTravelHelper — Streamlit UI for local Hugging Face travel text analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nlp_engine import (
    DEFAULT_ASPECTS,
    DEFAULT_INTENTS,
    DEFAULT_TOPICS,
    NER_MODEL_ID,
    SENTIMENT_MODEL_ID,
    ZEROSHOT_MODEL_ID,
    analyze_aspect_sentiment,
    analyze_overall_sentiment,
    classify_intent,
    detect_topics,
    extract_entities,
    load_ner_pipeline,
    load_sentiment_pipeline,
    load_zeroshot_pipeline,
)

st.set_page_config(
    page_title="MyTravelHelper — Trợ lý Du lịch",
    layout="wide",
)


def ensure_models_loaded() -> None:
    """Display a startup loading screen while caching all NLP models into RAM."""
    if st.session_state.get("models_ready"):
        return

    placeholder = st.empty()
    with placeholder.container():
        st.markdown("## Đang khởi động MyTravelHelper...")
        st.caption(
            "Vui lòng đợi trong giây lát. Hệ thống đang nạp các mô hình AI vào bộ nhớ "
            "(chỉ thực hiện một lần khi khởi chạy)."
        )
        progress_bar = st.progress(0)
        status_text = st.empty()

        steps = [
            ("1/3 · Đang tải mô hình phân tích cảm xúc...", load_sentiment_pipeline, 33),
            (
                "2/3 · Đang tải mô hình phân loại đa nhiệm (mDeBERTa-v3)...",
                load_zeroshot_pipeline,
                66,
            ),
            ("3/3 · Đang tải mô hình nhận diện thực thể (NER)...", load_ner_pipeline, 100),
        ]
        for message, loader, pct in steps:
            status_text.info(message)
            loader()
            progress_bar.progress(pct)

    placeholder.empty()
    st.session_state["models_ready"] = True


ensure_models_loaded()

SENTIMENT_BADGES = {
    "positive": ("🟢 Tích cực", "green"),
    "neutral": ("🟡 Trung lập", "orange"),
    "negative": ("🔴 Tiêu cực", "red"),
    "not_mentioned": ("⚪ Không đề cập", "gray"),
}

ENTITY_COLORS = {
    "LOC": "#1f77b4",
    "ORG": "#2ca02c",
    "PER": "#9467bd",
    "MISC": "#ff7f0e",
}

SAMPLE_REVIEWS = {
    "Mẫu 1 — Đánh giá hỗn hợp": (
        "Khách sạn ở Đà Lạt có vị trí rất đẹp gần hồ Xuân Hương, nhân viên lễ tân "
        "nhiệt tình và đồ ăn sáng ngon. Tuy nhiên phòng hơi nhỏ và giá cuối tuần khá đắt."
    ),
    "Mẫu 2 — Đánh giá tiêu cực": (
        "Dịch vụ quá tệ, nhận phòng chậm 1 tiếng, điều hòa hỏng và đồ ăn nguội lạnh."
    ),
    "Mẫu 3 — Đánh giá tiếng Anh": (
        "Amazing resort in Phu Quoc! The rooms were spotless, the staff was super "
        "friendly, and the seafood buffet was delicious for a very reasonable price."
    ),
}

SAMPLE_REQUESTS = {
    "Mẫu 1 — Đặt phòng": (
        "Tôi muốn đặt 2 phòng khách sạn tại Hội An gần phố cổ cho gia đình vào cuối tuần này."
    ),
    "Mẫu 2 — Tìm điểm đến & Ăn uống": (
        "Gợi ý giúp tôi lịch trình du lịch Đà Nẵng 3 ngày 2 đêm và các quán ăn ngon nổi tiếng."
    ),
    "Mẫu 3 — Yêu cầu tiếng Anh": (
        "I want to book a flight from Hanoi to Tokyo with Vietnam Airlines and stay near Shinjuku."
    ),
}


def on_review_sample_change() -> None:
    """Sync the review text area when a sample review is chosen."""
    selected = st.session_state.get("rev_sample_select", "(Tự nhập)")
    st.session_state["review_input"] = SAMPLE_REVIEWS.get(selected, "")


def on_request_sample_change() -> None:
    """Sync the request text area when a sample request is chosen."""
    selected = st.session_state.get("req_sample_select", "(Tự nhập)")
    st.session_state["request_input"] = SAMPLE_REQUESTS.get(selected, "")


def render_entity_badges(entities: list[dict]) -> None:
    """Render extracted NER entities as styled HTML badges."""
    if not entities:
        st.info("Không phát hiện thực thể nào trong văn bản.")
        return

    badges_html = []
    for ent in entities:
        color = ENTITY_COLORS.get(ent["type"], "#555555")
        badges_html.append(
            f"<span style='display:inline-block;padding:4px 10px;margin:4px;"
            f"border-radius:14px;background:{color};color:white;font-size:0.9rem;'>"
            f"<b>{ent['entity']}</b> <small>({ent['type']} · {ent['score']:.0%})</small></span>"
        )
    st.markdown("".join(badges_html), unsafe_allow_html=True)


st.title("MyTravelHelper — Trợ lý Phân tích Văn bản Du lịch")
st.caption(
    "Chạy 100% cục bộ bằng mô hình Hugging Face trên CPU · Giao diện Streamlit"
)

with st.sidebar:
    st.header("Cấu hình & Mô hình")
    st.markdown(
        f"""
        **Các mô hình đang sử dụng:**
        - **Cảm xúc:** `{SENTIMENT_MODEL_ID}`
        - **Phân loại đa nhiệm:** `{ZEROSHOT_MODEL_ID}`
        - **Nhận diện thực thể:** `{NER_MODEL_ID}`
        """
    )
    st.divider()
    aspect_threshold = st.slider(
        "Ngưỡng phát hiện khía cạnh",
        min_value=0.1,
        max_value=0.9,
        value=0.35,
        step=0.05,
    )
    topic_threshold = st.slider(
        "Ngưỡng phát hiện chủ đề",
        min_value=0.1,
        max_value=0.9,
        value=0.40,
        step=0.05,
    )
    st.info("Sử dụng `@st.cache_resource` giúp mỗi mô hình chỉ tải 1 lần vào RAM.")

tab_review, tab_request, tab_batch = st.tabs(
    [
        "Phân tích Đánh giá",
        "Phân tích Yêu cầu",
        "Phân tích Hàng loạt",
    ]
)

# --- TAB 1: TRAVEL REVIEW ANALYSIS ---
with tab_review:
    st.subheader("Phân tích Cảm xúc, Khía cạnh & Chủ đề")

    if "review_input" not in st.session_state:
        st.session_state["review_input"] = ""

    col_sample, _ = st.columns([2, 3])
    with col_sample:
        st.selectbox(
            "Chọn đánh giá mẫu:",
            ["(Tự nhập)"] + list(SAMPLE_REVIEWS.keys()),
            key="rev_sample_select",
            on_change=on_review_sample_change,
        )

    review_text = st.text_area(
        "Nhập nội dung đánh giá du lịch:",
        height=120,
        key="review_input",
    )

    custom_aspects = st.multiselect(
        "Các khía cạnh cần phân tích:",
        options=DEFAULT_ASPECTS + ["vị trí", "vệ sinh", "wifi"],
        default=DEFAULT_ASPECTS,
    )

    if st.button("Phân tích Đánh giá", type="primary"):
        if not review_text.strip():
            st.warning("Vui lòng nhập nội dung đánh giá.")
        else:
            with st.spinner("Đang phân tích đánh giá..."):
                overall = analyze_overall_sentiment(review_text)
                aspect_results = analyze_aspect_sentiment(
                    review_text,
                    aspects=custom_aspects or DEFAULT_ASPECTS,
                    presence_threshold=aspect_threshold,
                )
                topic_results = detect_topics(
                    review_text,
                    topics=DEFAULT_TOPICS,
                    threshold=topic_threshold,
                )

            label_text, _ = SENTIMENT_BADGES.get(
                overall["label"], (overall["label"], "gray")
            )
            st.markdown("### 1. Cảm xúc tổng quát")
            m1, m2 = st.columns(2)
            m1.metric("Kết luận", label_text)
            m2.metric("Độ tin cậy", f"{overall['score']:.2%}")

            st.markdown("### 2. Cảm xúc theo khía cạnh")
            aspect_cols = st.columns(len(aspect_results))
            for col, item in zip(aspect_cols, aspect_results):
                badge, _ = SENTIMENT_BADGES[item["sentiment"]]
                with col:
                    st.markdown(f"**{item['aspect']}**")
                    st.write(badge)
                    if item["mentioned"]:
                        st.caption(
                            f"Đề cập: {item['mention_score']:.0%} · Cảm xúc: {item['sentiment_score']:.0%}"
                        )
                    else:
                        st.caption(f"Điểm đề cập: {item['mention_score']:.0%}")

            st.markdown("### 3. Chủ đề được nhắc đến")
            df_topics = pd.DataFrame(topic_results)
            detected_only = df_topics[df_topics["detected"]]
            if not detected_only.empty:
                st.success(
                    "Chủ đề nổi bật: " + ", ".join(detected_only["topic"].tolist())
                )
            else:
                st.info("Không có chủ đề nào vượt ngưỡng tin cậy hiện tại.")
            st.bar_chart(df_topics.set_index("topic")["score"])

# --- TAB 2: USER REQUEST ANALYSIS ---
with tab_request:
    st.subheader("Phân loại Ý định & Trích xuất Thực thể")

    if "request_input" not in st.session_state:
        st.session_state["request_input"] = ""

    col_req_sample, _ = st.columns([2, 3])
    with col_req_sample:
        st.selectbox(
            "Chọn yêu cầu mẫu:",
            ["(Tự nhập)"] + list(SAMPLE_REQUESTS.keys()),
            key="req_sample_select",
            on_change=on_request_sample_change,
        )

    request_text = st.text_area(
        "Nhập yêu cầu của khách du lịch:",
        height=110,
        key="request_input",
    )

    if st.button("Phân tích Yêu cầu", type="primary"):
        if not request_text.strip():
            st.warning("Vui lòng nhập yêu cầu.")
        else:
            with st.spinner("Đang phân loại ý định và trích xuất thực thể..."):
                intents = classify_intent(request_text, DEFAULT_INTENTS)
                entities = extract_entities(request_text)

            top_intent = intents[0]
            st.markdown("### 1. Ý định chính")
            c1, c2 = st.columns(2)
            c1.metric("Ý định dự đoán", top_intent["intent"])
            c2.metric("Độ tin cậy", f"{top_intent['score']:.2%}")

            df_intents = pd.DataFrame(intents)
            st.bar_chart(df_intents.set_index("intent")["score"])

            st.markdown("### 2. Thực thể trích xuất")
            render_entity_badges(entities)
            if entities:
                st.dataframe(
                    pd.DataFrame(entities)[["entity", "type", "score"]],
                    use_container_width=True,
                )

# --- TAB 3: BATCH ANALYSIS ---
with tab_batch:
    st.subheader("Phân tích nhanh nhiều đánh giá cùng lúc")
    batch_input = st.text_area(
        "Nhập mỗi đánh giá trên 1 dòng:",
        value="\n".join(SAMPLE_REVIEWS.values()),
        height=150,
    )
    if st.button("Chạy phân tích hàng loạt"):
        lines = [line.strip() for line in batch_input.splitlines() if line.strip()]
        if not lines:
            st.warning("Vui lòng nhập ít nhất 1 dòng đánh giá.")
        else:
            rows = []
            progress = st.progress(0)
            for idx, line in enumerate(lines):
                sent = analyze_overall_sentiment(line)
                topics = detect_topics(line, threshold=topic_threshold)
                top_topics = [t["topic"] for t in topics if t["detected"]]
                rows.append(
                    {
                        "Đánh giá": line,
                        "Cảm xúc": sent["label"],
                        "Độ tin cậy": round(sent["score"], 4),
                        "Chủ đề phát hiện": ", ".join(top_topics) or "(không rõ)",
                    }
                )
                progress.progress((idx + 1) / len(lines))

            df_batch = pd.DataFrame(rows)
            st.dataframe(df_batch, use_container_width=True)
            st.download_button(
                "Tải kết quả CSV",
                data=df_batch.to_csv(index=False).encode("utf-8-sig"),
                file_name="mytravelhelper_batch_results.csv",
                mime="text/csv",
            )
