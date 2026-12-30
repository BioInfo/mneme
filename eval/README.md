# Evaluation Harness

Measure retrieval quality so changes to the embedder, reranker, or chunking are
judged by numbers instead of guesses. Reports **recall@k** and **MRR** for each
search mode (`vector`, `fts`, `hybrid`, `rerank`).

## Why

Run it before and after you change the embedding model or the reranker. If the
number didn't move, the change didn't help.

## The query set

A query set is a JSONL file. Each line maps a natural-language query to the
session that *should* be retrieved:

```json
{"query": "what did we do with the vector db migration", "session_id": "abcd1234-..."}
```

Your own query set lives at `eval/queries.jsonl` and is **gitignored**, because it
names your sessions and topics. The repo has the harness and a made-up example.

## Workflow

```bash
# 1. Generate a template from your own most-recent sessions
./venv/bin/python eval/make_queryset.py --n 40

# 2. Edit eval/queries.jsonl: replace each "TODO" with a query you'd type

# 3. Capture a baseline before any change
./venv/bin/python eval/run_eval.py --save

# 4. Make a change (swap the embedder, add a reranker, change chunking, reindex)

# 5. Re-run and compare against the saved baseline in eval/results/
./venv/bin/python eval/run_eval.py
```

## Reading the output

```
mode    R@1    R@5    R@10   MRR     n
--------------------------------------
vector  0.741  0.889  0.889  0.802   27
fts     0.630  0.852  0.889  0.720   27
hybrid  0.704  0.889  0.926  0.788   27
rerank  0.815  0.926  0.926  0.864   27

best by MRR: rerank (0.864)
```

See [`results.example.json`](results.example.json) for the full structure of a
saved baseline. It has the metrics for each mode and the queries it missed.

- **recall@k**: the share of queries whose target session is in the top *k*.
- **MRR**: mean reciprocal rank. It goes up when the right session is nearer the top.

## Notes

- Build the query set from sessions you remember well, so you know the right answer. 30-50 rows spanning different topics gives a stable
  signal; fewer than ~20 is noisy.
- A query set is a snapshot of your index. Regenerate it after a large reindex
  if old sessions age out of relevance.
