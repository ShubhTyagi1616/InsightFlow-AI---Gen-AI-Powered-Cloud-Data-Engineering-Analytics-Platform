
import os

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# =====================================================
# MODEL CONFIGURATION
# =====================================================

MODEL_NAME = (
    "cardiffnlp/"
    "twitter-xlm-roberta-base-sentiment"
)

MAX_LENGTH = 128

DEFAULT_BATCH_SIZE = 16

CPU_THREADS = min(8, os.cpu_count() or 1)


# =====================================================
# SENTIMENT ANALYSIS ENGINE
# =====================================================

class ReviewSentimentModel:

    def __init__(
        self,
        model_name=MODEL_NAME,
        max_length=MAX_LENGTH,
        cpu_threads=CPU_THREADS,
        local_files_only=False
    ):

        if max_length < 1:
            raise ValueError(
                "Maximum token length must be positive."
            )

        if cpu_threads < 1:
            raise ValueError(
                "CPU thread count must be positive."
            )

        self.model_name = model_name
        self.max_length = max_length

        self.device = torch.device("cpu")

        torch.set_num_threads(cpu_threads)

        # Load pretrained tokenizer

        # Preserve the original XLM-RoBERTa tokenization behavior.
        # The Mistral-specific regex patch is not applicable to this model.
        # Compatibility verified using multilingual regression test cases.
        self.tokenizer = AutoTokenizer.from_pretrained(
        self.model_name,
        local_files_only=local_files_only,
        fix_mistral_regex=False
        )

        # Load pretrained sentiment model

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                self.model_name,
                local_files_only=local_files_only
            )
            .to(self.device)
        )

        # Disable training-specific behavior

        self.model.eval()

        # Extract sentiment labels from model configuration

        self.labels = {
            int(index): str(label).strip().lower()
            for index, label
            in self.model.config.id2label.items()
        }

        expected_labels = {
            "positive",
            "neutral",
            "negative"
        }

        if set(self.labels.values()) != expected_labels:

            raise ValueError(
                f"Unexpected model labels: {self.labels}"
            )

    # =================================================
    # BATCH SENTIMENT PREDICTION
    # =================================================

    def predict_batch(
        self,
        reviews,
        batch_size=DEFAULT_BATCH_SIZE
    ):

        if batch_size < 1:

            raise ValueError(
                "Batch size must be positive."
            )

        if not isinstance(reviews, (list, tuple)):

            raise TypeError(
                "Reviews must be a list or tuple."
            )

        if not reviews:

            return []

        if any(
            not isinstance(review, str)
            or not review.strip()
            for review in reviews
        ):

            raise ValueError(
                "Every review must contain nonempty text."
            )

        results = []

        # Process reviews in smaller batches

        for start in range(
            0,
            len(reviews),
            batch_size
        ):

            batch = [
                review.strip()
                for review in reviews[
                    start:start + batch_size
                ]
            ]

            # Convert text into model input tensors

            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            # Run inference without gradient calculations

            with torch.inference_mode():

                outputs = self.model(**inputs)

                logits = outputs.logits

                probabilities = torch.softmax(
                    logits,
                    dim=1
                ).cpu()

            # Convert probabilities into structured results

            for row in probabilities:

                scores = {
                    self.labels[index]: float(value)
                    for index, value
                    in enumerate(row.tolist())
                }

                sentiment_label = max(
                    scores,
                    key=scores.get
                )

                confidence = scores[sentiment_label]

                sentiment_score = (
                    scores["positive"]
                    - scores["negative"]
                )

                results.append({

                    "sentiment_label":
                        sentiment_label,

                    "sentiment_score":
                        round(sentiment_score, 4),

                    "confidence":
                        round(confidence, 4),

                    "positive_probability":
                        round(scores["positive"], 4),

                    "neutral_probability":
                        round(scores["neutral"], 4),

                    "negative_probability":
                        round(scores["negative"], 4),

                    "model":
                        self.model_name

                })

        return results

    # =================================================
    # SINGLE REVIEW PREDICTION
    # =================================================

    def predict(self, review):

        return self.predict_batch(
            [review],
            batch_size=1
        )[0]
