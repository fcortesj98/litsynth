# 0002. Paper identity and deduplication

- **Status:** accepted; rules updated by [ADR 0017](0017-web-results-and-preprints.md)
- **Date:** 2026-12-03

## Context

The same work arrives from several sources (OpenAlex, Semantic Scholar, arXiv, PubMed,
Crossref…) with different identifiers, spellings and metadata quality. It often exists both as an
arXiv preprint and as a published version with a different DOI. Without one identity policy,
screening, citations and "new since last run" would all treat duplicates as separate papers.

## Decision

**Canonical identifiers.** Every identifier is normalized on construction (`litsynth.core.ids`):

| Type | Canonical form |
|---|---|
| DOI | lowercase, no resolver prefix |
| arXiv | no version suffix |
| OpenAlex | `W` + digits |
| Semantic Scholar | 40 lowercase hex characters |
| PMID | digits, no leading zeros |
| PMCID | `PMC` + digits |

arXiv DataCite DOIs (`10.48550/arXiv.<id>`) are stored as `arxiv`, never as `doi`. The `doi`
field therefore always holds a published (or at least non-arXiv) DOI.

**Paper key.** Within a run, a paper's key is its highest-priority identifier, in the order
`doi > arxiv > openalex > s2 > pmid > pmcid`, formatted as `doi:10.1000/xyz`. A paper without an
identifier is keyed by a hash of its normalized title plus its year. Durable identity across runs
belongs to the paper registry (ADR 0003), because papers gain identifiers over time.

**Deduplication** (`litsynth.core.dedupe.deduplicate`):

1. Records that share any canonical identifier are the same work (union-find, so chains of shared
   identifiers join too).
2. Groups with the same normalized title also merge when all of these hold:
   - their years are unknown or differ by at most one;
   - their first authors' surnames match, or either is unknown;
   - they have no conflicting identifiers (different values for the same type).

   This merges an arXiv preprint with its published version, keeping both identifiers.
   Two records with the same title but different published DOIs stay separate (e.g. an erratum,
   or a conference and a journal version).
3. Output order follows each work's first appearance in the input.

**Merging** (`merge_papers`). Records are ranked: peer-reviewed first, then records with a DOI,
then the rest, keeping input order within a rank. Then:

| Field | Rule |
|---|---|
| Identifiers | For each type, the best-ranked record's value. This also resolves conflicting values when records were joined through a different shared identifier. |
| Title, venue, year, URL, peer-review status | The best-ranked record that has a value (published metadata wins). |
| Authors | The longest author list. |
| Abstract | The longest. |
| Citation count | The highest. |
| Retracted, open access | `True` if any record says so. |
| Sources | The union of all records' sources. |

## Consequences

- Screening, extraction and the report see each work once, and citations prefer the published
  version.
- Rules are deterministic, explainable and covered by unit tests; deduplication never calls an LLM.
- The title rule can rarely join two genuinely different works with the same title, the same first
  author and close years, when neither carries conflicting identifiers. This is accepted as rare.
- A shared identifier always wins, even if other identifiers conflict. Such conflicts come from
  bad source data and are resolved in favor of the published record.
- Changing these rules later changes paper keys and merge results. That needs a new ADR, and
  possibly a registry migration.
