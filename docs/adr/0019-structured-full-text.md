# 0019. Structured full text

- **Status:** accepted; extends [ADR 0011](0011-fulltext-routes.md) and
  [ADR 0012](0012-publisher-tdm-server.md)
- **Date:** 2026-12-23

## Context

A full text was one flat string. Extraction has to say in which section and on which page a
finding is, citation checks have to find the passage behind a claim, and splitting a text into
passages should not cross sections. The structure exists at the source and was lost on the way:
publisher and PubMed Central articles are XML with sections, and PDFs have pages and often an
outline.

Parsers considered for PDFs: pypdf (already a dependency), Docling (layout models, needs PyTorch
and model downloads) and GROBID (a separate Java server). On 14 PDFs of papers and one thesis,
pypdf with the rules below took at most 2 seconds each and found nearly all section titles.

## Decision

- **A text and positions in it.** `ParsedText` holds the text once; each `Section` (title, kind,
  level) and each page start is a position in that text, checked when the object is made. A quote
  found in the text therefore always has an exact section and page. `Document` carries them.
- **Sections have a kind** (introduction, methods, results, ..., references), from their title. A
  subsection with an unknown title takes the kind of its parent. References and acknowledgements
  stay in the text but are not `content`.
- **Structure travels as tagged text.** A tool result is a string, so `litsynth-tdm` answers with
  Markdown headings and `--- Page 3 ---` lines (`parsing.render`), which `parsing.parse_text`
  reads back. PubMed Central text already comes with Markdown headings.
- **litsynth reads the PDFs itself.** The arXiv and Semantic Scholar tools save the PDF and return
  its text without the outline. A route's `pdf_file` names that file, which is then read instead
  of the answer. The answer is the fallback.
- **PDFs are read behind an interface**, `PdfParser`, implemented with pypdf plus rules:
  - titles come from the outline, from usual names ("Conclusions") and from numbering. Numbered
    lists look like titles line by line, so the numbering is chosen over the whole document: the
    best chain in which each number can follow the one before;
  - lines are joined into paragraphs, words split at a line end are joined (a hyphen stays if the
    word is written with it elsewhere), and repeated page headers and page numbers are removed.
- **Full text needs 5,000 characters, references not counted** (was 2,000, all counted), so a
  one-page abstract with a reference list is not taken for an article.

## Consequences

- Phases 9 and 10 can point to a section and a page. Web and XML texts have sections but no pages.
- Tables, equations and figures are not rebuilt, and a figure caption can end up inside the
  paragraph around it. If this matters, a Docling implementation of `PdfParser` can be added.
- A PDF without outline, numbering or usual titles is one untitled section.
- Very short papers (under 5,000 characters) count as having no full text; `min_chars` can be
  lowered per route.
