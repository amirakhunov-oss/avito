"""TF-IDF baseline for the Stepik article-retrieval assignment."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError:
    TfidfVectorizer = None


class TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def clean_html(value: object) -> str:
    if pd.isna(value):
        return ""
    parser = TextExtractor()
    parser.feed(str(value))
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip().lower()


def char_ngrams(text: str) -> Counter[str]:
    padded = f" {text} "
    return Counter(padded[i : i + size] for size in range(3, 6) for i in range(len(padded) - size + 1))


def tokenize(text: object) -> list[str]:
    return re.findall(r"[\w-]+", str(text).lower(), flags=re.UNICODE)


def make_normalizer() -> Callable[[object], str]:
    try:
        import pymorphy3
    except ImportError as error:
        raise RuntimeError("Install pymorphy3 to use normalized text modes") from error

    morph = pymorphy3.MorphAnalyzer()

    @lru_cache(maxsize=100_000)
    def normalize_token(token: str) -> str:
        if re.fullmatch(r"[а-яё-]+", token):
            return morph.parse(token)[0].normal_form
        return token

    def normalize_text(text: object) -> str:
        return " ".join(normalize_token(token) for token in tokenize(text))

    return normalize_text


def transform_text(text: object, mode: str, normalizer: Callable[[object], str] | None) -> str:
    original = str(text)
    if mode == "original":
        return original
    assert normalizer is not None
    normalized = normalizer(original)
    return normalized if mode == "normalized" else f"{original} {normalized}"


def top_indexes(scores: np.ndarray, top_k: int) -> list[int]:
    return np.argsort(-scores, kind="stable")[:top_k].tolist()


class SmallDatasetCharRetriever:
    """Dependency-free character retriever, intended only for synthetic smoke tests."""

    def __init__(self, texts: pd.Series, article_ids: np.ndarray) -> None:
        self.article_ids = article_ids.astype(int)
        self.documents = [char_ngrams(text) for text in texts]
        document_frequency: Counter[str] = Counter()
        for document in self.documents:
            document_frequency.update(document.keys())
        count = len(self.documents)
        self.idf = {term: np.log((count + 1) / (freq + 1)) + 1 for term, freq in document_frequency.items()}

    def rank(self, query: object, top_k: int) -> list[int]:
        query_terms = char_ngrams(str(query).lower())
        scores = [
            sum(query_count * document.get(term, 0) * self.idf.get(term, 0) ** 2 for term, query_count in query_terms.items())
            for document in self.documents
        ]
        return top_indexes(np.asarray(scores), top_k)


class CharTfidfRetriever:
    def __init__(self, texts: pd.Series) -> None:
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
        self.article_matrix = self.vectorizer.fit_transform(texts)

    def rank(self, query: object, top_k: int) -> list[int]:
        query_vector = self.vectorizer.transform([str(query).lower()])
        # TF-IDF vectors are L2-normalized, so the dot product is cosine similarity.
        scores = (query_vector @ self.article_matrix.T).toarray().ravel()
        return top_indexes(scores, top_k)


class BM25Retriever:
    """Small in-memory BM25 implementation; suitable for this 793-document corpus."""

    def __init__(
        self,
        texts: pd.Series,
        k1: float = 1.5,
        b: float = 0.75,
        query_transform: Callable[[object], str] = str,
    ) -> None:
        tokenized = [tokenize(text) for text in texts]
        self.document_count = len(tokenized)
        self.lengths = np.asarray([len(document) for document in tokenized], dtype=float)
        self.average_length = float(self.lengths.mean()) or 1.0
        self.k1 = k1
        self.b = b
        self.query_transform = query_transform
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for document_index, document in enumerate(tokenized):
            for term, frequency in Counter(document).items():
                self.postings.setdefault(term, []).append((document_index, frequency))

    def score(self, query: object) -> np.ndarray:
        scores = np.zeros(self.document_count)
        for term in set(tokenize(self.query_transform(query))):
            postings = self.postings.get(term, [])
            if not postings:
                continue
            document_frequency = len(postings)
            idf = np.log(1 + (self.document_count - document_frequency + 0.5) / (document_frequency + 0.5))
            for document_index, term_frequency in postings:
                norm = term_frequency + self.k1 * (1 - self.b + self.b * self.lengths[document_index] / self.average_length)
                scores[document_index] += idf * term_frequency * (self.k1 + 1) / norm
        return scores

    def rank(self, query: object, top_k: int) -> list[int]:
        scores = self.score(query)
        return top_indexes(scores, top_k)


class RRF:
    def __init__(self, retrievers: list[object], rrf_k: int, candidate_k: int) -> None:
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def rank(self, query: object, top_k: int) -> list[int]:
        scores: Counter[int] = Counter()
        for retriever in self.retrievers:
            for position, document_index in enumerate(retriever.rank(query, self.candidate_k), start=1):
                scores[document_index] += 1 / (self.rrf_k + position)
        return [document_index for document_index, _ in scores.most_common(top_k)]


def average_precision_at_10(prediction: list[int], truth: list[int]) -> float:
    relevant = set(truth)
    if not relevant:
        return 0.0
    score = hits = 0.0
    for position, article_id in enumerate(prediction[:10], start=1):
        if article_id in relevant:
            hits += 1
            score += hits / position
    return score / min(len(relevant), 10)


def validate_answer(answer: pd.DataFrame, expected_query_ids: pd.Series, article_ids: set[int]) -> None:
    if list(answer.columns) != ["query_id", "answer"]:
        raise ValueError("answer.csv must contain exactly query_id and answer columns")
    if answer["query_id"].duplicated().any() or set(answer["query_id"]) != set(expected_query_ids):
        raise ValueError("answer.csv query_id values must match test.f exactly")
    for value in answer["answer"]:
        ids = [int(x) for x in str(value).split()]
        if len(ids) > 10 or len(ids) != len(set(ids)) or not set(ids).issubset(article_ids):
            raise ValueError("Invalid article IDs in answer.csv")


def read_input(data_dir: Path, name: str) -> pd.DataFrame:
    feather_path = data_dir / f"{name}.f"
    if not feather_path.exists():
        raise FileNotFoundError(f"Expected Feather input file: {feather_path}")
    return pd.read_feather(feather_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/answer.csv"))
    parser.add_argument("--strategy", choices=("char", "bm25", "rrf"), default="bm25")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--k1", type=float, default=2.0)
    parser.add_argument("--b", type=float, default=0.5)
    parser.add_argument("--title-weight", type=int, default=3)
    parser.add_argument("--text-mode", choices=("original", "normalized", "combined"), default="combined")
    args = parser.parse_args()

    articles = read_input(args.data_dir, "articles")
    calibration = read_input(args.data_dir, "calibration")
    test = read_input(args.data_dir, "test")
    articles["title_text"] = articles["title"].fillna("").astype(str).str.lower()
    articles["body_text"] = articles["body"].map(clean_html)
    base_text = (articles["title_text"] + " ") * args.title_weight + articles["body_text"]
    normalizer = make_normalizer() if args.text_mode != "original" else None
    articles["text"] = base_text.map(lambda text: transform_text(text, args.text_mode, normalizer))

    article_ids = articles["article_id"].to_numpy(dtype=int)
    char_retriever = None
    if args.strategy in ("char", "rrf"):
        if TfidfVectorizer is None:
            print("Character retriever: dependency-free fallback (synthetic smoke tests only)")
            char_retriever = SmallDatasetCharRetriever(articles["text"], article_ids)
        else:
            print("Character retriever: scikit-learn character TF-IDF")
            char_retriever = CharTfidfRetriever(articles["text"])
    query_transform = lambda query: transform_text(query, args.text_mode, normalizer)
    bm25_retriever = (
        BM25Retriever(articles["text"], k1=args.k1, b=args.b, query_transform=query_transform)
        if args.strategy in ("bm25", "rrf")
        else None
    )

    if args.strategy == "char":
        assert char_retriever is not None
        retriever = char_retriever
    elif args.strategy == "bm25":
        assert bm25_retriever is not None
        retriever = bm25_retriever
    else:
        assert char_retriever is not None and bm25_retriever is not None
        retriever = RRF([char_retriever, bm25_retriever], args.rrf_k, args.candidate_k)
    print(f"Strategy: {args.strategy}; k1={args.k1}; b={args.b}; title_weight={args.title_weight}; text_mode={args.text_mode}")

    def retrieve(query: object) -> list[int]:
        indexes = retriever.rank(query, top_k=10)
        return article_ids[indexes].tolist()

    calibration_scores = [
        average_precision_at_10(retrieve(row.query_text), [int(x) for x in row.ground_truth.split()])
        for row in calibration.itertuples(index=False)
    ]
    print(f"Calibration MAP@10: {np.mean(calibration_scores):.4f}")

    if args.calibration_only:
        return

    answer = pd.DataFrame({
        "query_id": test["query_id"],
        "answer": test["query_text"].map(lambda query: " ".join(map(str, retrieve(query)))),
    })
    validate_answer(answer, test["query_id"], set(article_ids.astype(int)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    answer.to_csv(args.output, index=False)
    print(f"Valid answer written to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
