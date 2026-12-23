# 0021. Passage search

- **Status:** accepted
- **Date:** 2026-12-23

## Context

A full text is too long to hand to a model whole: screening read only its first and last
characters. Screening, extraction and citation checks need the parts of a text that are about
something, with their section and page. The data is small (tens to thousands of papers, tens of
passages each), on one computer, and may not leave it.

## Decision

- **Passages of up to 350 tokens** of the embedding model, made of whole sentences from one section,
  repeating up to 50 tokens of the one before. A passage is a position in the text
  ([ADR 0019](0019-structured-full-text.md)). References and acknowledgements are left out.
- **Vectors from a local open-weight model** through sentence-transformers, behind the `Embedder`
  interface. The default is `bge-small-en-v1.5` (MIT license, 384 numbers per vector), pinned to an
  exact revision. Paper and section title are put before each passage, so it keeps its context.
- **LanceDB** (Apache 2.0) in `data/passages`, behind the `PassageStore` interface. It runs inside
  the process and has vector search, keyword search (BM25) and filters. Alternatives: Chroma and
  Qdrant want a server for the same features; `sqlite-vec` has no approximate index and would need
  the keyword search built separately.
- **Three rankings, combined by reciprocal rank fusion**: meaning (vectors), keywords, and metadata
  (paper title, section title, authors, venue, year). Only places count, since the scores have no
  common scale. All passages of a paper share most of their metadata, so that ranking only orders
  what the other two found, and passages with the same score share a place.
- **Exact vector search up to 50,000 passages**, then an HNSW index. An exact search is
  fast at this size and misses nothing.
- **The index is derived data.** The registry holds the texts; `PassageIndex.sync` adds new or
  changed ones and drops deleted ones. Another model or passage size gives another signature, and
  the index is rebuilt.
- **Removing a paper writes the table anew.** LanceDB marks rows as deleted and keeps older
  versions, which would leave a publisher's text on disk after `litsynth texts --delete`.
- **Heavy libraries are imported when first used.** PyTorch is the processor-only build; on Linux it
  comes from PyTorch's own index, since the default package brings GPU libraries.

## Measured

On 603 passages of 8 papers, with 15 questions made from randomly drawn passages (10 in other
words than the text, 5 with a term from it). A question counts as found if the passage it was made
from is among the first five; other passages may answer it too.

| Ranking | Found in first 5 | Other words (10) | A term (5) |
|---|---|---|---|
| Meaning | 7 | 4 | 3 |
| Keywords | 9 | 4 | 5 |
| Meaning + keywords | 9 | 5 | 4 |
| All three, metadata 0.5 | 8 | 4 | 4 |

- **Fusion did not beat keywords alone on this set.** Meaning and keywords miss different questions,
  and fusion keeps most of what each finds. 15 questions are too few to tell small differences
  apart, so the defaults follow common practice instead of these figures, with one exception:
- **Metadata weighs 0.25, not 0.5.** It helped a little when a question named an author and cost a
  little otherwise, because common words such as "model" also match titles.
- **The titles in front of a passage made no clear difference** (7 of 15 found by meaning with both
  titles, 7 with the section title, 9 with none). They stay, since a passage can depend on them.
- Indexing takes about 0.05 s per passage on a 16-thread processor, once per text. A search takes
  under 0.1 s once the model is loaded.

## Consequences

- The installation grows by about 1 GB, mostly PyTorch, and the model is a 130 MB download.
- The first search of a session takes some seconds to load the libraries.
- The default model reads English. Another language needs another model in `config/retrieval.yaml`.
- The weights should be measured again with more papers and questions.
