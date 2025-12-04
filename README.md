NLP Analysis of Four Fantasy Texts
==================================

This project compares four provided stories using basic NLTK workflows. It tokenizes, stems, lemmatizes, counts named entities, and inspects trigram overlap to spot common topics and stylistic fingerprints.

How to run
----------
- Python 3.12+ with `nltk` installed (`pip install nltk` if needed).
- From the project root run: `python analysis.py`
- Results are printed to the console and captured in `analysis_output.txt` (regenerate it by re-running the command).
- The script defaults to the four supplied files. Pass custom files as arguments to override: `python analysis.py new1.txt new2.txt`.

Design and classes
------------------
- `ensure_nltk_assets()`: Verifies required tokenizers, taggers, and corpora exist; attempts a quiet download if they are missing.
- `TextAnalyzer`: Core class that holds the text and exposes cached properties for:
  - `tokens`: Word-tokenized list filtered to items containing alphabetic characters.
  - `clean_tokens`: Lowercased tokens with punctuation and NLTK English stopwords removed.
  - `lemmatized`: Lemmas derived from POS tags (mapped to WordNet’s POS subset).
  - `stemmed`: Porter stemming over the cleaned tokens.
  - `top_lemmas(n)` / `top_stems(n)`: Frequency helpers that surface the most common tokens.
  - `named_entity_count()`: Counts named entities from `nltk.ne_chunk`.
  - `trigram_counts(...)`: Produces a `Counter` of trigram frequencies for downstream overlap checks.
- Utility helpers:
  - `jaccard_similarity(...)`: Measures trigram set overlap.
  - `analyze_files(...)`: Orchestrates the pipeline for the provided file list and prints summaries.

What the analysis shows
-----------------------
- Common tokens: The three `RJ_*` files share “romeo”, “juliet”, “amidst”, “love”, and “fate”, clearly signaling Romeo & Juliet retellings. `Martin.txt` instead surfaces “aldric”, “alysanne”, “torran”, “shadow”, “sword”, and “house”, marking it as a distinct dark-fantasy plot about House Eldermore.
- Named entities: `Martin.txt` has 179 recognized entities, reflecting many character and place mentions. The `RJ_*` texts are leaner: 15 (Lovecraft), 14 (Martin), and 23 (Tolkein).
- Trigram similarity to `RJ_Tolkein.txt`: Jaccard overlaps are `0.000` (Martin), `0.000` (RJ_Lovecraft), and `0.011` (RJ_Martin). Even though the overlap is small, RJ_Martin is the closest match.

Subject and authorship inferences
---------------------------------
- Subjects: `Martin.txt` is a gothic fantasy about House Eldermore; the three `RJ_*` pieces are stylistic rewrites of *Romeo and Juliet* (Lovecraftian, GRRM-like, and Tolkien-esque respectively).
- Likely author of `RJ_Tolkein.txt`: The n-gram overlap and shared vocabulary lean toward the same writer as `RJ_Martin.txt`, though the evidence is slight due to the texts’ brevity.

Limitations
-----------
- Stopword removal and punctuation stripping are aggressive and may hide stylistic function-word patterns.
- Lemmatization uses simple POS mapping; it is not as rich as a full parser.
- Named entities rely on NLTK’s default chunker and can over- or under-count fantasy names.
- Trigram Jaccard overlap is a coarse similarity measure; larger corpora or additional stylometric metrics (e.g., character n-grams, sentence length variance) would yield stronger evidence.

