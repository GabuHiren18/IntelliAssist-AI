"""
llm_client.py
Unified interface for generating text with whichever backend is configured:
- "openai": OpenAI Chat Completions API
- "gemini": Google Gemini API
- "local" : a free Hugging Face seq2seq model (flan-t5), no API key needed

This lets the whole RAG pipeline call `generate()` without caring which
backend is active, and lets the project run and be demoed with zero cost.
"""
from __future__ import annotations

from config import (
    resolve_backend,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LOCAL_GENERATION_MODEL,
)


class LLMClient:
    def __init__(self):
        self.backend = resolve_backend()
        self._local_pipeline = None  # lazy-loaded

        if self.backend == "openai":
            from openai import OpenAI
            self._openai_client = OpenAI(api_key=OPENAI_API_KEY)

        elif self.backend == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            self._gemini_model = genai.GenerativeModel(GEMINI_MODEL)

        # "local" backend is lazy-loaded on first use to keep app startup fast

    def _load_local_pipeline(self):
        if self._local_pipeline is None:
            from transformers import pipeline
            self._local_pipeline = pipeline(
                "text2text-generation",
                model=LOCAL_GENERATION_MODEL,
            )
        return self._local_pipeline

    def generate(self, prompt: str, max_tokens: int = 400) -> str:
        if self.backend == "openai":
            response = self._openai_client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "You are IntelliAssist AI, a precise, helpful document assistant. Only answer using the provided context. If the answer isn't in the context, say so clearly."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=0.2,
            )
            return response.choices[0].message.content.strip()

        if self.backend == "gemini":
            response = self._gemini_model.generate_content(prompt)
            return (response.text or "").strip()

        # local fallback
        pipe = self._load_local_pipeline()
        result = pipe(prompt, max_new_tokens=max_tokens, do_sample=False)
        return result[0]["generated_text"].strip()
