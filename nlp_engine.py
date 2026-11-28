"""NLP inference engine for MyTravelHelper using local Hugging Face models."""

from __future__ import annotations

import streamlit as st
from transformers import pipeline

SENTIMENT_MODEL_ID = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
ZEROSHOT_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
NER_MODEL_ID = "Babelscape/wikineural-multilingual-ner"

DEFAULT_ASPECTS = [
    "giá cả",
    "dịch vụ",
    "phòng ốc",
    "đồ ăn",
]

DEFAULT_TOPICS = [
    "thức ăn",
    "chỗ ở",
    "giá cả",
    "phương tiện giao thông",
    "dịch vụ",
    "cảnh quan",
    "vệ sinh",
]

DEFAULT_INTENTS = [
    "đặt phòng khách sạn",
    "tìm kiếm địa điểm du lịch",
    "hỏi thông tin chuyến bay / di chuyển",
    "gợi ý lịch trình & ăn uống",
    "hỏi giá cả & khuyến mãi",
    "khiếu nại / hỗ trợ dịch vụ",
]


@st.cache_resource(show_spinner=False)
def load_sentiment_pipeline():
    """Load and cache the multilingual sentiment classification pipeline on CPU."""
    return pipeline("text-classification", model=SENTIMENT_MODEL_ID, device=-1)


@st.cache_resource(show_spinner=False)
def load_zeroshot_pipeline():
    """Load and cache the multilingual zero-shot NLI pipeline on CPU."""
    return pipeline("zero-shot-classification", model=ZEROSHOT_MODEL_ID, device=-1)


@st.cache_resource(show_spinner=False)
def load_ner_pipeline():
    """Load and cache the multilingual NER pipeline on CPU."""
    return pipeline(
        "ner",
        model=NER_MODEL_ID,
        aggregation_strategy="simple",
        device=-1,
    )


def analyze_overall_sentiment(text: str) -> dict:
    """Predict overall sentiment label and confidence score for a review."""
    pipe = load_sentiment_pipeline()
    result = pipe(text, truncation=True)[0]
    return {"label": result["label"], "score": float(result["score"])}


def analyze_aspect_sentiment(
    text: str,
    aspects: list[str] | None = None,
    presence_threshold: float = 0.35,
) -> list[dict]:
    """Perform zero-shot aspect-based sentiment analysis (ABSA) on a review."""
    aspects = aspects or DEFAULT_ASPECTS
    zs_pipe = load_zeroshot_pipeline()

    # Step 1: Detect which aspects are mentioned in the review
    presence = zs_pipe(text, candidate_labels=aspects, multi_label=True)
    presence_map = dict(zip(presence["labels"], presence["scores"]))

    results = []
    for aspect in aspects:
        mention_score = float(presence_map.get(aspect, 0.0))
        if mention_score < presence_threshold:
            results.append(
                {
                    "aspect": aspect,
                    "mentioned": False,
                    "mention_score": mention_score,
                    "sentiment": "not_mentioned",
                    "sentiment_score": 0.0,
                }
            )
            continue

        # Step 2: Classify sentiment specifically for the mentioned aspect
        polar_labels = [
            f"{aspect} tích cực",
            f"{aspect} trung lập",
            f"{aspect} tiêu cực",
        ]
        polar = zs_pipe(text, candidate_labels=polar_labels, multi_label=False)
        top_label = polar["labels"][0]
        top_score = float(polar["scores"][0])

        if "tích cực" in top_label:
            sentiment = "positive"
        elif "tiêu cực" in top_label:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        results.append(
            {
                "aspect": aspect,
                "mentioned": True,
                "mention_score": mention_score,
                "sentiment": sentiment,
                "sentiment_score": top_score,
            }
        )
    return results


def detect_topics(
    text: str,
    topics: list[str] | None = None,
    threshold: float = 0.40,
) -> list[dict]:
    """Detect topics mentioned in a travel review using multi-label zero-shot classification."""
    topics = topics or DEFAULT_TOPICS
    zs_pipe = load_zeroshot_pipeline()
    res = zs_pipe(text, candidate_labels=topics, multi_label=True)
    return [
        {
            "topic": label,
            "score": float(score),
            "detected": float(score) >= threshold,
        }
        for label, score in zip(res["labels"], res["scores"])
    ]


def classify_intent(
    text: str,
    intents: list[str] | None = None,
) -> list[dict]:
    """Classify user intent from a travel request using zero-shot classification."""
    intents = intents or DEFAULT_INTENTS
    zs_pipe = load_zeroshot_pipeline()
    res = zs_pipe(text, candidate_labels=intents, multi_label=False)
    return [
        {"intent": label, "score": float(score)}
        for label, score in zip(res["labels"], res["scores"])
    ]


def extract_entities(text: str) -> list[dict]:
    """Extract named entities (LOC, ORG, PER, MISC) from text."""
    ner_pipe = load_ner_pipeline()
    raw_entities = ner_pipe(text)
    return [
        {
            "entity": ent["word"],
            "type": ent["entity_group"],
            "score": float(ent["score"]),
            "start": int(ent["start"]),
            "end": int(ent["end"]),
        }
        for ent in raw_entities
    ]
