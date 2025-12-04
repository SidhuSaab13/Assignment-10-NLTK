"""NLP analysis for the provided fantasy and Romeo & Juliet texts."""

from __future__ import annotations

import argparse
import string
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import nltk
from nltk import ne_chunk, pos_tag, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.util import ngrams


def ensure_nltk_assets() -> None:
    """Download the NLTK data needed for tokenization and NER if missing."""
    required = {
        "punkt": "tokenizers/punkt",
        "averaged_perceptron_tagger": "taggers/averaged_perceptron_tagger",
        "maxent_ne_chunker": "chunkers/maxent_ne_chunker",
        "words": "corpora/words",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
        "stopwords": "corpora/stopwords",
    }
    for pkg, locator in required.items():
        try:
            nltk.data.find(locator)
        except LookupError:
            nltk.download(pkg, quiet=True)


def wordnet_pos(tag: str) -> str:
    """Map treebank POS tags to wordnet's limited POS tagset."""
    if tag.startswith("J"):
        return "a"
    if tag.startswith("V"):
        return "v"
    if tag.startswith("N"):
        return "n"
    if tag.startswith("R"):
        return "r"
    return "n"


class TextAnalyzer:
    """Encapsulates token, trigram, and named-entity analysis for a document."""

    def __init__(self, name: str, text: str, language: str = "english") -> None:
        self.name = name
        self.text = text
        self.language = language
        self._tokens: List[str] | None = None
        self._clean_tokens: List[str] | None = None
        self._lemmatized: List[str] | None = None
        self._stemmed: List[str] | None = None

        self.stop_words = set(stopwords.words(language))
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()

    @property
    def tokens(self) -> List[str]:
        """Tokenize the raw text and cache the result."""
        if self._tokens is None:
            raw_tokens = word_tokenize(self.text)
            self._tokens = [t for t in raw_tokens if any(ch.isalpha() for ch in t)]
        return self._tokens

    @property
    def clean_tokens(self) -> List[str]:
        """Lowercase, strip punctuation, and drop stopwords."""
        if self._clean_tokens is None:
            punctuation = set(string.punctuation)
            lowered = [t.lower() for t in self.tokens]
            filtered = [
                t.strip(string.punctuation)
                for t in lowered
                if t.lower() not in self.stop_words and t not in punctuation
            ]
            self._clean_tokens = [t for t in filtered if t]
        return self._clean_tokens

    @property
    def lemmatized(self) -> List[str]:
        """Lemmatize tokens using their POS tags."""
        if self._lemmatized is None:
            tagged = pos_tag(self.clean_tokens)
            self._lemmatized = [
                self.lemmatizer.lemmatize(token, wordnet_pos(tag)) for token, tag in tagged
            ]
        return self._lemmatized

    @property
    def stemmed(self) -> List[str]:
        """Apply Porter stemming to cleaned tokens."""
        if self._stemmed is None:
            self._stemmed = [self.stemmer.stem(token) for token in self.clean_tokens]
        return self._stemmed

    def top_tokens(self, tokens: Iterable[str], n: int = 20) -> List[Tuple[str, int]]:
        return Counter(tokens).most_common(n)

    def top_lemmas(self, n: int = 20) -> List[Tuple[str, int]]:
        return self.top_tokens(self.lemmatized, n)

    def top_stems(self, n: int = 20) -> List[Tuple[str, int]]:
        return self.top_tokens(self.stemmed, n)

    def named_entity_count(self) -> int:
        """Count named entities as identified by NLTK's NE chunker."""
        tagged = pos_tag(word_tokenize(self.text))
        tree = ne_chunk(tagged, binary=False)
        return sum(1 for chunk in tree if hasattr(chunk, "label"))

    def trigram_counts(self, normalized: Sequence[str] | None = None) -> Counter:
        tokens = normalized if normalized is not None else self.lemmatized
        return Counter(ngrams(tokens, 3))


def jaccard_similarity(counter_a: Counter, counter_b: Counter) -> float:
    """Compute Jaccard similarity on the set of n-grams."""
    set_a, set_b = set(counter_a), set(counter_b)
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def analyze_files(file_paths: Sequence[Path]) -> None:
    ensure_nltk_assets()
    analyzers = []
    for path in file_paths:
        name = path.stem
        text = read_text(path)
        analyzers.append(TextAnalyzer(name=name, text=text))

    print("Top tokens (lemmatized):")
    for analyzer in analyzers:
        print(f"\n{name_header(analyzer.name)}")
        for token, freq in analyzer.top_lemmas():
            print(f"{token:15} {freq}")

    print("\nTop tokens (stemmed):")
    for analyzer in analyzers:
        print(f"\n{name_header(analyzer.name)}")
        for token, freq in analyzer.top_stems():
            print(f"{token:15} {freq}")

    print("\nNamed entity counts:")
    for analyzer in analyzers:
        count = analyzer.named_entity_count()
        print(f"{analyzer.name:20} {count}")

    print("\nTrigram overlap with the last text:")
    if len(analyzers) >= 2:
        target = analyzers[-1]
        target_trigrams = target.trigram_counts()
        for analyzer in analyzers[:-1]:
            overlap = jaccard_similarity(target_trigrams, analyzer.trigram_counts())
            print(f"{analyzer.name:20} -> {target.name}: {overlap:.3f}")


def name_header(name: str) -> str:
    return f"---- {name} ----"


def default_files() -> List[Path]:
    return [
        Path("Martin.txt"),
        Path("RJ_Lovecraft.txt"),
        Path("RJ_Martin.txt"),
        Path("RJ_Tolkein.txt"),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NLTK analysis on provided texts.")
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        default=default_files(),
        help="Text files to analyze (default: built-in assignment files).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze_files(args.files)
