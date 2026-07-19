"""Supervised query-label propagation fused with anchor-augmented passage BM25.

The calibration labels are used as ordinary training data.  During cross-
validation, both the character TF-IDF vocabulary and the label scores for a
validation query are built exclusively from the corresponding training fold.
The test set is never used for fitting or tuning.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold

from run_retrieval import (
    BM25Retriever,
    average_precision_at_10,
    clean_html,
    make_normalizer,
    read_input,
    tokenize,
    transform_text,
    validate_answer,
)


ARTICLE_LINK = re.compile(
    r"support\.avito\.ru/(?:pro/|travel/)?articles/(\d+)", re.IGNORECASE
)
LONG_ENTITY = re.compile(
    r"<id>|\b(?:заказ|объявление|товар)[а-я]*\s*[№#:]?\s*\d+\b|\b\d{4,}\b",
    re.IGNORECASE,
)
POLITE_WORDS = re.compile(
    r"\b(?:здравствуйте|здраствуйте|привет|добрый\s+(?:день|вечер|утро)|"
    r"пожалуйста|подскажите|скажите|спасибо|заранее\s+спасибо)\b",
    re.IGNORECASE,
)


def make_passages(
    article_id: int,
    title: str,
    body: str,
    size: int,
    overlap: int,
) -> list[tuple[int, str]]:
    words = tokenize(body)
    if not words:
        return [(article_id, title)]
    step = size - overlap
    return [
        (article_id, f"{title} {' '.join(words[start : start + size])}")
        for start in range(0, len(words), step)
    ]


def parse_ground_truth(series: pd.Series) -> list[list[int]]:
    return [[int(value) for value in str(item).split()] for item in series]


def row_minmax(values: np.ndarray) -> np.ndarray:
    low = values.min(axis=1, keepdims=True)
    high = values.max(axis=1, keepdims=True)
    return (values - low) / (high - low + 1e-9)


def normalize_query(value: object) -> str:
    """Remove high-frequency politeness and instance-specific identifiers."""
    text = str(value).lower().replace("ё", "е")
    text = LONG_ENTITY.sub(" ", text)
    text = POLITE_WORDS.sub(" ", text)
    return re.sub(r"[^\w]+", " ", text).strip()


def collect_inbound_anchors(articles: pd.DataFrame) -> dict[int, list[str]]:
    """Collect corpus-internal link text as alternate names for target articles."""
    valid_ids = set(articles["article_id"].astype(int))
    anchors: dict[int, list[str]] = defaultdict(list)
    for row in articles.itertuples(index=False):
        soup = BeautifulSoup(str(row.body), "html.parser")
        for link in soup.find_all("a", href=True):
            match = ARTICLE_LINK.search(str(link["href"]))
            if not match:
                continue
            target = int(match.group(1))
            text = link.get_text(" ", strip=True).lower()
            if target in valid_ids and text and text not in anchors[target]:
                anchors[target].append(text)
    return anchors


def build_passage_retriever(
    articles: pd.DataFrame, anchor_weight: int
) -> tuple[BM25Retriever, np.ndarray]:
    anchors = collect_inbound_anchors(articles)
    passages: list[tuple[int, str]] = []
    for row in articles.itertuples(index=False):
        title = "" if pd.isna(row.title) else str(row.title).lower()
        inbound = " ".join(anchors.get(int(row.article_id), []))
        augmented_title = f"{title} {(inbound + ' ') * anchor_weight}".strip()
        passages.extend(
            make_passages(
                int(row.article_id), augmented_title, clean_html(row.body), 180, 45
            )
        )

    normalizer = make_normalizer()
    texts = pd.Series(
        [transform_text(text, "combined", normalizer) for _, text in passages]
    )
    retriever = BM25Retriever(
        texts,
        k1=2.0,
        b=0.5,
        query_transform=lambda query: transform_text(query, "combined", normalizer),
    )
    passage_article_ids = np.asarray([article_id for article_id, _ in passages])
    return retriever, passage_article_ids


def bm25_article_scores(
    queries: pd.Series,
    retriever: BM25Retriever,
    passage_article_ids: np.ndarray,
    article_ids: np.ndarray,
) -> np.ndarray:
    positions = {article_id: index for index, article_id in enumerate(article_ids)}
    result = np.zeros((len(queries), len(article_ids)), dtype=np.float32)
    for query_index, query in enumerate(queries):
        best = np.full(len(article_ids), -np.inf, dtype=np.float32)
        for article_id, score in zip(
            passage_article_ids, retriever.score(query), strict=True
        ):
            position = positions[int(article_id)]
            if score > best[position]:
                best[position] = score
        result[query_index] = best
    return result


def label_matrix(
    labels: list[list[int]], label_ids: np.ndarray
) -> np.ndarray:
    positions = {article_id: index for index, article_id in enumerate(label_ids)}
    matrix = np.zeros((len(labels), len(label_ids)), dtype=np.float32)
    for row_index, row_labels in enumerate(labels):
        for article_id in row_labels:
            matrix[row_index, positions[article_id]] = 1.0
    return matrix


def query_label_scores(
    train_queries: pd.Series,
    train_labels: np.ndarray,
    evaluation_queries: pd.Series,
    neighbor_k: int,
    analyzer: str,
    ngram_range: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Score each article label from the closest labelled user questions."""
    vectorizer = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        min_df=1,
        max_df=0.98,
        sublinear_tf=True,
    )
    train_vectors = vectorizer.fit_transform(
        train_queries.fillna("").map(normalize_query)
    )
    evaluation_vectors = vectorizer.transform(
        evaluation_queries.fillna("").map(normalize_query)
    )
    similarities = (evaluation_vectors @ train_vectors.T).toarray()

    scores = np.zeros((len(evaluation_queries), train_labels.shape[1]), dtype=np.float32)
    for label_index in range(train_labels.shape[1]):
        matching = similarities[:, train_labels[:, label_index] > 0]
        if matching.shape[1] == 0:
            continue
        take = min(neighbor_k, matching.shape[1])
        scores[:, label_index] = np.sort(matching, axis=1)[:, -take:].sum(axis=1)
    return scores, similarities.max(axis=1)


def query_ensemble_scores(
    train_queries: pd.Series,
    train_labels: np.ndarray,
    evaluation_queries: pd.Series,
    neighbor_k: int,
    word_share: float,
) -> tuple[np.ndarray, np.ndarray]:
    char_scores, confidence = query_label_scores(
        train_queries,
        train_labels,
        evaluation_queries,
        neighbor_k,
        analyzer="char_wb",
        ngram_range=(3, 5),
    )
    word_scores, _ = query_label_scores(
        train_queries,
        train_labels,
        evaluation_queries,
        neighbor_k,
        analyzer="word",
        ngram_range=(1, 3),
    )
    combined = (
        (1.0 - word_share) * row_minmax(char_scores)
        + word_share * row_minmax(word_scores)
    )
    return combined, confidence


def transductive_smoothing(
    queries: pd.Series,
    scores: np.ndarray,
    neighbors: int,
    beta: float,
    iterations: int,
) -> np.ndarray:
    """Smooth label scores over an unlabeled query-only k-NN graph."""
    if len(queries) < 2:
        return scores
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        sublinear_tf=True,
    )
    vectors = vectorizer.fit_transform(queries.fillna("").map(normalize_query))
    similarities = (vectors @ vectors.T).toarray()
    np.fill_diagonal(similarities, 0.0)
    take = min(neighbors, len(queries) - 1)
    indexes = np.argpartition(similarities, -take, axis=1)[:, -take:]
    graph = np.zeros_like(similarities)
    rows = np.arange(len(queries)).reshape(-1, 1)
    graph[rows, indexes] = similarities[rows, indexes]
    graph /= graph.sum(axis=1, keepdims=True) + 1e-9

    smoothed = scores.copy()
    for _ in range(iterations):
        smoothed = beta * scores + (1.0 - beta) * (graph @ smoothed)
    return row_minmax(smoothed)


def adaptive_fusion(
    query_scores: np.ndarray,
    bm25_scores: np.ndarray,
    confidence: np.ndarray,
    threshold: float,
    low_query_weight: float,
    high_query_weight: float,
) -> np.ndarray:
    query_weight = np.where(
        confidence >= threshold, high_query_weight, low_query_weight
    ).reshape(-1, 1)
    return query_weight * query_scores + (1.0 - query_weight) * bm25_scores


def continuous_fusion(
    query_scores: np.ndarray,
    bm25_scores: np.ndarray,
    confidence: np.ndarray,
    intercept: float,
    slope: float,
    min_query_weight: float,
    max_query_weight: float,
) -> np.ndarray:
    """Blend branches with a clipped linear function of query confidence."""
    query_weight = np.clip(
        intercept + slope * confidence,
        min_query_weight,
        max_query_weight,
    ).reshape(-1, 1)
    return query_weight * query_scores + (1.0 - query_weight) * bm25_scores


def fuse_scores(
    query_scores: np.ndarray,
    bm25_scores: np.ndarray,
    confidence: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    if args.fusion_policy == "continuous":
        return continuous_fusion(
            query_scores,
            bm25_scores,
            confidence,
            args.linear_intercept,
            args.linear_slope,
            args.min_query_weight,
            args.max_query_weight,
        )
    return adaptive_fusion(
        query_scores,
        bm25_scores,
        confidence,
        args.confidence_threshold,
        args.low_query_weight,
        args.high_query_weight,
    )


def expand_label_scores(
    scores: np.ndarray, label_ids: np.ndarray, article_ids: np.ndarray
) -> np.ndarray:
    positions = {article_id: index for index, article_id in enumerate(article_ids)}
    expanded = np.zeros((scores.shape[0], len(article_ids)), dtype=np.float32)
    for label_index, article_id in enumerate(label_ids):
        expanded[:, positions[int(article_id)]] = scores[:, label_index]
    return expanded


def rankings(scores: np.ndarray, article_ids: np.ndarray) -> np.ndarray:
    return article_ids[np.argsort(-scores, axis=1, kind="stable")[:, :10]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("answer.csv")
    )
    parser.add_argument("--neighbor-k", type=int, default=5)
    parser.add_argument("--anchor-weight", type=int, default=2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--word-share", type=float, default=0.3)
    parser.add_argument("--confidence-threshold", type=float, default=0.4)
    parser.add_argument("--low-query-weight", type=float, default=0.4)
    parser.add_argument("--high-query-weight", type=float, default=0.55)
    parser.add_argument(
        "--fusion-policy", choices=("binary", "continuous"), default="continuous"
    )
    parser.add_argument("--linear-intercept", type=float, default=0.05)
    parser.add_argument("--linear-slope", type=float, default=0.9)
    parser.add_argument("--min-query-weight", type=float, default=0.3)
    parser.add_argument("--max-query-weight", type=float, default=0.55)
    parser.add_argument("--transductive-blend", type=float, default=0.0)
    parser.add_argument("--transductive-neighbors", type=int, default=5)
    parser.add_argument("--transductive-beta", type=float, default=0.5)
    parser.add_argument("--transductive-iterations", type=int, default=20)
    parser.add_argument("--transductive-margin-threshold", type=float)
    args = parser.parse_args()
    for name in (
        "word_share",
        "confidence_threshold",
        "low_query_weight",
        "high_query_weight",
    ):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name.replace('_', '-')} must be between zero and one")
    if args.low_query_weight > args.high_query_weight:
        parser.error("--low-query-weight cannot exceed --high-query-weight")
    if not 0 <= args.min_query_weight <= args.max_query_weight <= 1:
        parser.error("continuous query weights must satisfy 0 <= min <= max <= 1")
    if args.linear_slope < 0:
        parser.error("--linear-slope cannot be negative")
    if not 0 <= args.transductive_blend <= 1 or not 0 <= args.transductive_beta <= 1:
        parser.error("transductive blend and beta must be between zero and one")
    if args.transductive_neighbors < 1 or args.transductive_iterations < 1:
        parser.error("transductive neighbors and iterations must be positive")
    if (
        args.transductive_margin_threshold is not None
        and args.transductive_margin_threshold < 0
    ):
        parser.error("--transductive-margin-threshold cannot be negative")
    if args.neighbor_k < 1 or args.anchor_weight < 0 or args.folds < 2:
        parser.error("neighbor-k must be positive, anchor-weight non-negative, and folds at least two")

    articles = read_input(args.data_dir, "articles")
    calibration = read_input(args.data_dir, "calibration")
    test = read_input(args.data_dir, "test")
    article_ids = articles["article_id"].to_numpy(dtype=int)
    ground_truth = parse_ground_truth(calibration["ground_truth"])
    label_ids = np.asarray(sorted({item for row in ground_truth for item in row}))
    labels = label_matrix(ground_truth, label_ids)

    bm25, passage_article_ids = build_passage_retriever(
        articles, args.anchor_weight
    )
    calibration_bm25 = row_minmax(
        bm25_article_scores(
            calibration["query_text"], bm25, passage_article_ids, article_ids
        )
    )

    oof_scores = np.zeros_like(calibration_bm25)
    splitter = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    for train_indexes, validation_indexes in splitter.split(calibration):
        fold_label_scores, confidence = query_ensemble_scores(
            calibration.iloc[train_indexes]["query_text"],
            labels[train_indexes],
            calibration.iloc[validation_indexes]["query_text"],
            args.neighbor_k,
            args.word_share,
        )
        if args.transductive_blend:
            smoothed = transductive_smoothing(
                calibration.iloc[validation_indexes]["query_text"],
                fold_label_scores,
                args.transductive_neighbors,
                args.transductive_beta,
                args.transductive_iterations,
            )
            blend = np.full(len(fold_label_scores), args.transductive_blend)
            if args.transductive_margin_threshold is not None:
                top_two = np.partition(fold_label_scores, -2, axis=1)[:, -2:]
                margin = top_two[:, 1] - top_two[:, 0]
                blend *= margin < args.transductive_margin_threshold
            fold_label_scores = (
                (1.0 - blend.reshape(-1, 1)) * fold_label_scores
                + blend.reshape(-1, 1) * smoothed
            )
        expanded = expand_label_scores(
            fold_label_scores, label_ids, article_ids
        )
        oof_scores[validation_indexes] = fuse_scores(
            expanded,
            calibration_bm25[validation_indexes],
            confidence,
            args,
        )

    oof_rankings = rankings(oof_scores, article_ids)
    oof_map = np.mean(
        [
            average_precision_at_10(prediction.tolist(), truth)
            for prediction, truth in zip(oof_rankings, ground_truth, strict=True)
        ]
    )
    print(
        f"Strict {args.folds}-fold MAP@10: {oof_map:.4f}; "
        f"neighbor_k={args.neighbor_k}; anchor_weight={args.anchor_weight}; "
        f"fusion_policy={args.fusion_policy}"
    )

    test_bm25 = row_minmax(
        bm25_article_scores(test["query_text"], bm25, passage_article_ids, article_ids)
    )
    test_label_scores, test_confidence = query_ensemble_scores(
        calibration["query_text"],
        labels,
        test["query_text"],
        args.neighbor_k,
        args.word_share,
    )
    if args.transductive_blend:
        smoothed = transductive_smoothing(
            test["query_text"],
            test_label_scores,
            args.transductive_neighbors,
            args.transductive_beta,
            args.transductive_iterations,
        )
        blend = np.full(len(test_label_scores), args.transductive_blend)
        if args.transductive_margin_threshold is not None:
            top_two = np.partition(test_label_scores, -2, axis=1)[:, -2:]
            margin = top_two[:, 1] - top_two[:, 0]
            blend *= margin < args.transductive_margin_threshold
        test_label_scores = (
            (1.0 - blend.reshape(-1, 1)) * test_label_scores
            + blend.reshape(-1, 1) * smoothed
        )
    test_expanded = expand_label_scores(
        test_label_scores, label_ids, article_ids
    )
    test_scores = fuse_scores(
        test_expanded,
        test_bm25,
        test_confidence,
        args,
    )
    test_rankings = rankings(test_scores, article_ids)

    answer = pd.DataFrame(
        {
            "query_id": test["query_id"],
            "answer": [" ".join(map(str, row)) for row in test_rankings],
        }
    )
    validate_answer(answer, test["query_id"], set(article_ids))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    answer.to_csv(args.output, index=False)
    print(f"Valid answer written to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
