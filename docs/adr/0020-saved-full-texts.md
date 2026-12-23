# 0020. Saved full texts

- **Status:** accepted; adds to the schema of [ADR 0003](0003-paper-registry-storage.md) and
  replaces two consequences of [ADR 0018](0018-memory-of-earlier-runs.md)
- **Date:** 2026-12-23

## Context

A full text was used once, to screen a paper, and then lost. A paper accepted by an earlier run was
extracted from its abstract, and another brief on the same topic downloaded the same texts again.
Splitting texts into passages, extraction and citation checks all need the texts to stay.

## Decision

- **Full texts are kept in the registry** (schema v4):
  `texts(paper_id, route, text, layout_json, saved_at)`. `layout_json` holds the sections and pages
  of [ADR 0019](0019-structured-full-text.md). One database keeps a text, its paper and its
  decisions together, and there are no loose files to match with papers.
- **One text per paper, shared by all briefs.** What a paper says does not depend on the question.
- **Texts are saved right after they are fetched**, not at the end of the run, so a run that fails
  later does not lose them. If saving fails, the run goes on and says so.
- **Every route is saved, publisher routes included.** Whether an agreement allows local copies is
  for the user of the key to check. The route and the date are kept with each text, and
  `litsynth texts --route <name> --delete` removes the texts of one route.
- **Deleting really removes the text from the file**: SQLite overwrites deleted content
  (`secure_delete`) and the write-ahead log is emptied.
- **Which texts a run fetches**, at most `max_full_text` counting the saved ones it judges:
  papers left to judge come first, by score; then papers accepted earlier whose text is not saved,
  which need it for the extraction only and are not judged again.
- **Only `full_text` documents are saved**, never an abstract used in place of a text.

## Consequences

- A text is downloaded once. `--fresh` judges papers again but uses the saved texts.
- A text saved for one brief also settles a paper that another brief left as `no_pdf`.
- After an improvement of the parser, saved texts keep their old sections until they are deleted.
- The registry grows by about the size of the texts (roughly 0.1 MB per paper).
- A paper accepted earlier whose text cannot be fetched is asked for again in each run with room.
- PDFs that open-access tools download stay in `LITSYNTH_DATA_DIR/fulltext`; `litsynth texts` does
  not delete them. Publisher PDFs are never written there.
