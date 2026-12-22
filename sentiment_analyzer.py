"""
sentiment_analyzer.py
Two features in one module, as listed in the project spec:

1. Sentiment analysis of the user's chat message (positive/negative/neutral)
   using a local Hugging Face DistilBERT model.
2. Lightweight intent classification (question / command / complaint /
   greeting / other) using fast keyword + heuristic rules, so the app stays
   responsive without needing a second heavy model just for intent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from transformers import pipeline

from config import SENTIMENT_MODEL

_QUESTION_WORDS = ("what", "why", "how", "when", "where", "who", "which", "explain", "define")
_COMMAND_WORDS = ("summarize", "summarise", "list", "show", "generate", "create", "translate", "compare", "extract")
_COMPLAINT_WORDS = ("not working", "error", "wrong", "issue", "problem", "doesn't", "isn't", "fail")
_GREETING_WORDS = ("hi", "hello", "hey", "thanks", "thank you", "bye")


@dataclass
class MessageAnalysis:
    sentiment: str        # POSITIVE / NEGATIVE / NEUTRAL
    sentiment_score: float
    intent: str            # question / command / complaint / greeting / statement


class SentimentIntentAnalyzer:
    def __init__(self, model_name: str = SENTIMENT_MODEL):
        self.pipe = pipeline("sentiment-analysis", model=model_name)

    def _classify_intent(self, text: str) -> str:
        lowered = text.lower().strip()
        words = re.findall(r"[a-z']+", lowered)

        if len(words) <= 4 and any(re.search(rf"\b{re.escape(w)}\b", lowered) for w in _GREETING_WORDS):
            return "greeting"
        if any(w in lowered for w in _COMPLAINT_WORDS):
            return "complaint"
        if lowered.endswith("?") or (words and words[0] in _QUESTION_WORDS):
            return "question"
        if words and words[0] in _COMMAND_WORDS:
            return "command"
        return "statement"

    def analyze(self, text: str) -> MessageAnalysis:
        if not text.strip():
            return MessageAnalysis(sentiment="NEUTRAL", sentiment_score=0.0, intent="statement")

        result = self.pipe(text[:512])[0]  # DistilBERT SST-2 truncation-safe
        sentiment = result["label"].upper()
        score = round(float(result["score"]), 3)
        intent = self._classify_intent(text)

        return MessageAnalysis(sentiment=sentiment, sentiment_score=score, intent=intent)
