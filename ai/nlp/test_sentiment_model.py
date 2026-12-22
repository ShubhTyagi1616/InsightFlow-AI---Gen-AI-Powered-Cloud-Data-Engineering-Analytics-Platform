
import argparse
import math

from collections import Counter
from time import perf_counter

from sentiment_model import ReviewSentimentModel


# =====================================================
# TEST DATASET
# =====================================================

TEST_REVIEWS = [

    # English - Positive

    (
        "English",
        "The food was absolutely delicious and fresh.",
        "positive"
    ),
    (
        "English",
        "Excellent packaging and super fast delivery.",
        "positive"
    ),
    (
        "English",
        "Amazing taste and great value for money.",
        "positive"
    ),
    (
        "English",
        "I loved the food and will definitely order again.",
        "positive"
    ),

    # English - Negative

    (
        "English",
        "The delivery was extremely late and the food was cold.",
        "negative"
    ),
    (
        "English",
        "Very poor service and completely wasted my money.",
        "negative"
    ),
    (
        "English",
        "The packaging was damaged and the food was spilled.",
        "negative"
    ),
    (
        "English",
        "Worst experience ever. Never ordering again.",
        "negative"
    ),

    # English - Neutral

    (
        "English",
        "I ordered two pizzas and one cold drink.",
        "neutral"
    ),
    (
        "English",
        "The order was delivered at 7 PM.",
        "neutral"
    ),
    (
        "English",
        "The restaurant is located near the metro station.",
        "neutral"
    ),
    (
        "English",
        "The package contained rice and vegetables.",
        "neutral"
    ),

    # Hindi

    (
        "Hindi",
        "खाना बहुत स्वादिष्ट था और डिलीवरी भी जल्दी हुई।",
        "positive"
    ),
    (
        "Hindi",
        "खाना बिल्कुल खराब था और पैसे बर्बाद हो गए।",
        "negative"
    ),
    (
        "Hindi",
        "मैंने दो रोटी और एक सब्जी मंगवाई थी।",
        "neutral"
    ),

    # Hinglish

    (
        "Hinglish",
        "Khana bahut accha tha, delivery bhi fast thi.",
        "positive"
    ),
    (
        "Hinglish",
        "Khana bilkul bekar tha, paise waste ho gaye.",
        "negative"
    ),
    (
        "Hinglish",
        "Maine ek pizza aur do burger order kiye the.",
        "neutral"
    ),

    # Mixed sentiment - exploratory cases

    (
        "Mixed",
        "Food was good but delivery was very slow.",
        None
    ),
    (
        "Mixed",
        "Great taste but the price was too high.",
        None
    ),
    (
        "Mixed",
        "The delivery was fast but the food was disappointing.",
        None
    ),

    # Short reviews

    (
        "Short",
        "Amazing!",
        "positive"
    ),
    (
        "Short",
        "Terrible!",
        "negative"
    ),
    (
        "Short",
        "Received.",
        "neutral"
    )

]


# =====================================================
# RESULT VALIDATION
# =====================================================

def validate_results(results):

    valid_labels = {
        "positive",
        "negative",
        "neutral"
    }

    for index, result in enumerate(results):

        assert result["sentiment_label"] in valid_labels, (
            f"Invalid sentiment label at index {index}"
        )

        score = result["sentiment_score"]
        confidence = result["confidence"]

        assert math.isfinite(score)
        assert math.isfinite(confidence)

        assert -1 <= score <= 1, (
            f"Invalid sentiment score at index {index}"
        )

        assert 0 <= confidence <= 1, (
            f"Invalid confidence at index {index}"
        )

        probabilities = {

            "positive":
                result["positive_probability"],

            "neutral":
                result["neutral_probability"],

            "negative":
                result["negative_probability"]

        }

        assert all(
            math.isfinite(value) and 0 <= value <= 1
            for value in probabilities.values()
        )

        assert abs(
            sum(probabilities.values()) - 1
        ) <= 0.001, (
            f"Invalid probability sum at index {index}"
        )

        assert abs(
            confidence - max(probabilities.values())
        ) <= 0.001

        expected_score = (
            probabilities["positive"]
            - probabilities["negative"]
        )

        assert abs(
            score - expected_score
        ) <= 0.001

    print("\nOutput validation: PASSED")


# =====================================================
# INPUT VALIDATION TESTS
# =====================================================

def test_invalid_inputs(model):

    assert model.predict_batch([]) == []

    invalid_reviews = [
        [""],
        ["   "],
        [None],
        [123]
    ]

    for reviews in invalid_reviews:

        try:

            model.predict_batch(reviews)

        except (ValueError, TypeError):

            continue

        raise AssertionError(
            f"Invalid input was accepted: {reviews}"
        )

    try:

        model.predict_batch(
            ["Valid review"],
            batch_size=0
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Invalid batch size was accepted."
        )

    print("Input validation: PASSED")


# =====================================================
# MAIN TEST EXECUTION
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load the model only from local cache."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    args = parser.parse_args()

    if args.batch_size < 1:

        parser.error(
            "Batch size must be positive."
        )

    print("=" * 75)
    print("INSIGHTFLOW AI - SENTIMENT MODEL TEST")
    print("=" * 75)

    print("\nTotal test reviews:", len(TEST_REVIEWS))

    print("Batch size:", args.batch_size)

    print("Offline mode:", args.offline)

    # Load the model

    print("\nLoading sentiment model...")

    start = perf_counter()

    model = ReviewSentimentModel(
        local_files_only=args.offline
    )

    load_time = perf_counter() - start

    print(f"Model loaded in {load_time:.2f} seconds")

    print("Model labels:", model.labels)

    # Warm up the model

    print("\nWarming up model...")

    model.predict_batch(
        ["The food was excellent."],
        batch_size=1
    )

    # Extract review texts

    review_texts = [
        review[1]
        for review in TEST_REVIEWS
    ]

    # Run batch inference

    print("\nRunning batch sentiment inference...")

    start = perf_counter()

    results = model.predict_batch(
        review_texts,
        batch_size=args.batch_size
    )

    inference_time = perf_counter() - start

    assert len(results) == len(TEST_REVIEWS)

    # Evaluate predictions

    correct_predictions = 0

    evaluated_reviews = 0

    mismatches = []

    category_stats = {}

    for index, (test_case, result) in enumerate(
        zip(TEST_REVIEWS, results),
        start=1
    ):

        category, review, expected = test_case

        predicted = result["sentiment_label"]

        confidence = result["confidence"]

        sentiment_score = result["sentiment_score"]

        if expected is None:

            status = "EXPLORATORY"

        else:

            evaluated_reviews += 1

            stats = category_stats.setdefault(
                category,
                {"correct": 0, "total": 0}
            )

            stats["total"] += 1

            if predicted == expected:

                correct_predictions += 1

                stats["correct"] += 1

                status = "MATCH"

            else:

                status = "MISMATCH"

                mismatches.append({

                    "review": review,

                    "expected": expected,

                    "predicted": predicted,

                    "confidence": confidence

                })

        print("\n" + "-" * 75)

        print(f"Review {index}: {review}")

        print("Category:", category)

        print(
            "Expected:",
            expected or "Ambiguous / exploratory"
        )

        print("Predicted:", predicted)

        print(
            f"Sentiment score: {sentiment_score:.4f}"
        )

        print(
            f"Confidence: {confidence * 100:.2f}%"
        )

        print("Status:", status)

    # Validate model outputs

    validate_results(results)

    test_invalid_inputs(model)

    # Verify single review prediction

    single_result = model.predict(
        review_texts[0]
    )

    validate_results([single_result])

    print("Single review prediction: PASSED")

    # Calculate performance metrics

    agreement = (
        correct_predictions / evaluated_reviews * 100
        if evaluated_reviews else 0
    )

    reviews_per_second = (
        len(results) / inference_time
    )

    estimated_hours = (
        200000 / reviews_per_second / 3600
    )

    sentiment_distribution = Counter(
        result["sentiment_label"]
        for result in results
    )

    average_confidence = (
        sum(
            result["confidence"]
            for result in results
        ) / len(results)
    )

    # Print final summary

    print("\n" + "=" * 75)

    print("FINAL TEST SUMMARY")

    print("=" * 75)

    print("Model:", model.model_name)

    print("Total test reviews:", len(results))

    print("Evaluated reviews:", evaluated_reviews)

    print(
        "Exploratory reviews:",
        len(results) - evaluated_reviews
    )

    print("Correct predictions:", correct_predictions)

    print("Incorrect predictions:", len(mismatches))

    print(
        f"Test label agreement: {agreement:.2f}%"
    )

    print(
        f"Average confidence: "
        f"{average_confidence * 100:.2f}%"
    )

    print(
        f"Model loading time: {load_time:.2f} seconds"
    )

    print(
        f"Batch inference time: "
        f"{inference_time:.2f} seconds"
    )

    print(
        f"Processing speed: "
        f"{reviews_per_second:.2f} reviews/sec"
    )

    print(
        f"Preliminary 200K inference estimate: "
        f"{estimated_hours:.2f} hours"
    )

    print("\nSentiment distribution:")

    for label in ["positive", "neutral", "negative"]:

        print(
            f"  {label}: "
            f"{sentiment_distribution[label]}"
        )

    print("\nCategory-wise label agreement:")

    for category, stats in category_stats.items():

        percentage = (
            stats["correct"] / stats["total"] * 100
        )

        print(
            f"  {category}: "
            f"{stats['correct']}/{stats['total']} "
            f"({percentage:.2f}%)"
        )

    if mismatches:

        print("\nMISMATCHED PREDICTIONS")

        for item in mismatches:

            print("\nReview:", item["review"])

            print("Expected:", item["expected"])

            print("Predicted:", item["predicted"])

            print(
                f"Confidence: "
                f"{item['confidence'] * 100:.2f}%"
            )

    print("\n" + "=" * 75)

    print("MODEL SMOKE TEST COMPLETED SUCCESSFULLY")

    print("=" * 75)

    print(
        "Note: Smoke-test agreement and throughput "
        "are preliminary, not production accuracy "
        "or runtime guarantees."
    )


if __name__ == "__main__":

    main()
