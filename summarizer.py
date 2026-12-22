"""
summarizer.py
Safe PDF text summarization using Hugging Face DistilBART.

Long documents are split by TOKENS instead of characters so that
the model's maximum input length is never exceeded.
"""

from __future__ import annotations

from typing import List

from transformers import pipeline

from config import SUMMARIZATION_MODEL


class Summarizer:

    def __init__(self, model_name: str = SUMMARIZATION_MODEL):

        print("Loading summarization model...")

        self.pipe = pipeline(
            "summarization",
            model=model_name
        )

        self.tokenizer = self.pipe.tokenizer

        # Get the actual maximum input size supported by the model
        model_limit = getattr(
            self.pipe.model.config,
            "max_position_embeddings",
            1024
        )

        # Keep some safety space below the model limit
        self.max_input_tokens = min(model_limit - 50, 900)

        print(
            f"Summarization model loaded. "
            f"Maximum chunk size: {self.max_input_tokens} tokens"
        )

    def _split_into_chunks(self, text: str) -> List[str]:
        """
        Split text using tokens instead of characters.
        This prevents the 1024-token BART input limit error.
        """

        text = text.strip()

        if not text:
            return []

        # Convert text into token IDs
        token_ids = self.tokenizer.encode(
            text,
            add_special_tokens=False
        )

        chunks = []

        for start in range(
            0,
            len(token_ids),
            self.max_input_tokens
        ):

            chunk_ids = token_ids[
                start:start + self.max_input_tokens
            ]

            chunk_text = self.tokenizer.decode(
                chunk_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )

            if chunk_text.strip():
                chunks.append(chunk_text.strip())

        return chunks

    def _summarize_block(
        self,
        text: str,
        max_length: int,
        min_length: int
    ) -> str:

        text = text.strip()

        if not text:
            return ""

        # Count input tokens
        input_tokens = len(
            self.tokenizer.encode(
                text,
                add_special_tokens=False
            )
        )

        # For very short text, don't force an unnecessarily
        # large summary.
        if input_tokens < 30:
            return text

        # Summary should generally be shorter than input
        safe_max_length = min(
            max_length,
            max(20, input_tokens // 2)
        )

        safe_min_length = min(
            min_length,
            max(5, safe_max_length // 2)
        )

        # Make sure min < max
        if safe_min_length >= safe_max_length:
            safe_min_length = max(
                5,
                safe_max_length - 5
            )

        result = self.pipe(
            text,
            max_length=safe_max_length,
            min_length=safe_min_length,
            do_sample=False,
            truncation=True
        )

        return result[0]["summary_text"].strip()

    def summarize(
        self,
        full_text: str,
        style: str = "concise"
    ) -> str:
        """
        style:
        - concise: short summary
        - detailed: longer summary
        """

        full_text = full_text.strip()

        if not full_text:
            return "No text available for summarization."

        if style == "concise":
            max_len = 60
            min_len = 20
        else:
            max_len = 150
            min_len = 60

        # Split the complete document safely by TOKENS
        blocks = self._split_into_chunks(full_text)

        if not blocks:
            return "No text available for summarization."

        # Summarize every chunk
        partial_summaries = []

        for block in blocks:

            summary = self._summarize_block(
                block,
                max_len,
                min_len
            )

            if summary:
                partial_summaries.append(summary)

        if not partial_summaries:
            return "Unable to generate a summary."

        # If there is only one block, return it
        if len(partial_summaries) == 1:
            return partial_summaries[0]

        # Combine summaries
        combined = " ".join(partial_summaries)

        # Split combined text again if necessary
        final_blocks = self._split_into_chunks(combined)

        # Final reduce step
        final_summaries = []

        for block in final_blocks:

            summary = self._summarize_block(
                block,
                max_len,
                min_len
            )

            if summary:
                final_summaries.append(summary)

        return "\n\n".join(final_summaries)