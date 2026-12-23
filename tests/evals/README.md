# Screening eval

Measures how well `llm_screen`'s shortlist matches a person's labels, on any topic.

1. Describe the topic in `config/brief.yaml`.
2. Collect about 20 papers from the free scholarly sources (no LLM, no paid search):

   ```
   uv run python -m litsynth.evals.collect --out data/golden/my-topic
   ```

   Add `--query "..."` (repeatable) to mix in near misses; a set of only good papers says
   little about precision.
3. In `data/golden/my-topic/papers.yaml`, fill in `relevant:` with yes or no for every paper.
4. Run the eval with your model:

   ```
   uv run pytest tests/evals/test_screening.py -m eval -s
   ```

It prints precision, recall, and every disagreement with the model's reason. With about 20
papers, one paper can move recall by 10 points or more: read the numbers as a guide.

`data/` is git-ignored, so golden sets are private. To publish one, move its folder to
`tests/evals/screening/`.
