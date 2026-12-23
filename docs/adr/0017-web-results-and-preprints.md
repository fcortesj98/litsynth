# 0017. Web results and preprints in deduplication

- **Status:** accepted; updates the rules of [ADR 0002](0002-paper-identity-and-deduplication.md)
- **Date:** 2026-12-23

## Context

A real run listed about 20 of 526 works more than once:

- Web and Google Scholar results carry no identifier, although their link often holds one. They
  also have shortened titles ("A paper about ...") or the site's name in the title, so the title
  rule missed them. Without an identifier, no full text could be fetched either.
- PubMed writes "Liu Zhi-Song" where others write "Zhi-Song Liu".
- SSRN and Preprints.org give preprints their own DOI, and OpenAlex may list a preprint apart from
  the published paper, so their identifiers conflicted.

When a web result did merge with a paper, the paper could be labelled "web page".

## Decision

- **Identifiers from links** (`ids_from_url`). A record with no identifier gets the one in its
  link: a DOI in the path, or an arXiv, Semantic Scholar, PubMed or PMC page. Sites that add their
  own numbers after the DOI (Oxford University Press) are left out.
- **Same link, same work**, if one of the two has no identifier. Two papers that both have
  identifiers never merge on a link, since a link can lead to an issue or a repository page.
- **Site names** known to surround titles are removed from web results.
- **First authors match** if the surname of one is among the words of the other's name.
- **Preprints.** If either record is a preprint (arXiv only, or a DOI of SSRN, Preprints.org,
  ChemRxiv or Research Square), different DOI, OpenAlex and Semantic Scholar identifiers no longer
  block the title rule. Different arXiv, PubMed and PMC identifiers still do.
- **Merging.** Published DOIs rank above preprint DOIs, and web results come last. A web result
  gives the type only if no scholarly record is in the group, and the abstract only if no
  scholarly record has one.

## Consequences

- On that run, 526 works became 507. Every new merge was checked by hand and was correct.
- A conference paper and its journal version, with two published DOIs, still stay separate.
- A web page about a paper (a news item, a project page) stays separate unless its link holds the
  paper's identifier.
- bioRxiv and medRxiv preprints with their own DOI are not recognized: the prefix is shared with a
  journal publisher.
- Keys of some papers change from a title hash to an identifier. No registry migration is needed:
  the registry already looks papers up by identifier first, then by title.
