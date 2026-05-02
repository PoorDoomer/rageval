# rageval

`rageval` is a small production-shaped RAG evaluator you can demo locally:

```bash
rageval run --index ./examples/docs --questions ./examples/questions.json
```

It reports:

- Faithfulness: answer tokens grounded in retrieved context
- Answer relevancy: overlap between question intent and generated answer
- MRR@10: reciprocal rank of the expected source
- An HTML report with per-question evidence

The implementation is offline-first so it works in interviews without API keys. It uses a lexical retriever as the default engine and keeps the scoring interfaces simple enough to swap for Ragas, FAISS, or Chroma later.

## Screenshots

![rageval HTML report](screenshots/rageval-report.png)

![rageval summary](screenshots/rageval-summary.png)

![test results](screenshots/test-results.png)

## Development

```bash
python -m pip install -e .[dev]
pytest
rageval run --index examples/docs --questions examples/questions.json --output report.html
```
