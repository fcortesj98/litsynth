# 0011. Full-text routes

- **Status:** accepted; extended by [ADR 0019](0019-structured-full-text.md)
- **Date:** 2026-12-08

## Context

The shortlist needs full text for the second screening pass and for extraction. The roadmap
planned a custom MCP server that would resolve a DOI through Unpaywall, arXiv, PubMed Central
and publisher TDM APIs. The servers we already run for search (ADR 0010) offer most of that:

- pubmed-search-mcp `get_fulltext` reads Europe PMC and PMC JATS, then tries Unpaywall and CORE;
- paper-search-mcp `read_arxiv_paper` and `read_semantic_paper` download an open-access PDF and
  extract its text.

What they lack is access to publishers' text-and-data-mining APIs (Wiley, Elsevier, Springer
Nature), which need the user's keys and institutional entitlements.

## Decision

- **Routes are configuration.** `config/sources.yaml` has a `fulltext:` section. Each route is
  one tool of a declared server, with argument templates on the paper's identifiers
  (`{doi}`, `{arxiv}`, `{pmid}`, `{pmcid}`, `{s2}`, `{openalex}`) and `{save_path}`.
  - `needs` lists the identifiers a paper must have for the route to be tried.
  - `doi_prefixes` restricts a route to some publishers.
  - Routes are tried in file order, cheapest and most reliable first: PMC by PMCID and by PMID,
    arXiv, open access by DOI (Unpaywall, CORE), Semantic Scholar's open-access PDF.
- **An answer is full text only if it is long enough.** Several tools answer "Error: ..." or an
  abstract without flagging an error, so an answer shorter than `min_chars` (2,000 by default)
  is treated as "no text from this route", with its message kept for the run notes.
- **Calls share the search sources' safeguards.** Rate limit per route, timeout, retries of
  transient errors, the Sci-Hub/scraping deny-list, and a total time per fetch.
- **Downloads stay local.** Servers save PDFs under `LITSYNTH_DATA_DIR/fulltext`, which is not
  committed. Recorded fixtures replace article text with synthetic paragraphs.
- **Server settings that are not secrets can be fixed in the config** (`fixed_env`), e.g.
  raising pubmed-search-mcp's 20,000-character inline limit so whole articles come back.
- **A small custom server is added only for publisher TDM APIs** (Phase 5c): keys from `.env`,
  routing by DOI prefix, each publisher's rate limit.
- Options that reach content through a browser session or a proxy stay off.

## Consequences

- Most full text comes from maintained servers, with no parser of ours; adding a route is YAML.
- Text quality is whatever the server extracts (plain PDF text, or JATS rendered as Markdown).
  Phase 8 can add better parsing (GROBID or Docling) behind an interface.
- Many engineering papers have only a DOI, so their full text depends on Unpaywall, CORE,
  Semantic Scholar and, with keys, the publisher routes. Unpaywall needs the contact email.
- A paper with no route that works keeps its abstract, as before.
