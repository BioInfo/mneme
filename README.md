# Mneme

Mneme searches your past Claude Code sessions by meaning. It's for anyone who uses Claude Code a lot and wants to find an old conversation from what they remember about it.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![LanceDB](https://img.shields.io/badge/vector--db-LanceDB-orange.svg)](https://lancedb.com/)

---

## What it is

Claude Code stores every session as a JSONL file under `~/.claude/projects/`. After a few months you have hundreds of them, and `grep` doesn't help much if you've forgotten the exact words. Mneme indexes the files into a local LanceDB vector store, and you can search them by vector, full-text, hybrid or rerank.

A typical query: *"that time we debugged the LiteLLM gateway returning 401 for direct-API routes"*. Mneme can find the right session even if it never said "LiteLLM gateway" in those words.

Everything runs on your machine, with no API keys. You index when you want to, and search from the command line or a Claude Code skill.

## Quick start

```bash
git clone https://github.com/BioInfo/mneme.git
cd mneme

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp config.example.yaml config.yaml
# The defaults index ~/.claude/projects on the CPU. On Apple Silicon set
# device to "mps" in config.yaml, and on an NVIDIA GPU set it to "cuda".

./venv/bin/python -m mneme.cli index            # the first run downloads the model
./venv/bin/python -m mneme.cli search "that database migration we did"
```

The first index takes a while, because it embeds your whole history. After that, only files that changed are indexed again.

## How it works

```
Session JSONL files (~/.claude/projects/)
        │
        ▼
   Parser            extract message text, skip tool-result noise + thinking blocks
        │
        ▼
   Chunker           one chunk per message, 20 to 2000 chars (longer ones are cut)
        │
        ▼
   Embedder          nomic-embed-text-v1.5 (768-dim, MPS/CUDA/CPU)
        │
        ▼
   LanceDB           local vector store + FTS index
        │
        ▼
   Search ladder ───►  vector  →  fts  →  hybrid  →  rerank (bge-reranker-v2-m3)
```

The search modes, from cheapest to slowest:

| Mode | Method | When to use |
|------|--------|-------------|
| `vector` | dense cosine | the default; matches meaning only |
| `fts` | LanceDB BM25 | exact terms you remember |
| `hybrid` | dense + sparse fused | everyday queries |
| `rerank` | hybrid candidates re-scored by a cross-encoder | when you need the top hit to be right |

Rerank adds a few seconds and a 2.3 GB model download, and it puts the right session first more often (see Performance). It also favours sessions from the last month or so, because the newest decision is usually the one you want.

## Measure it on your own sessions

Mneme comes with an eval, so you can check whether a different embedder or reranker helps on your history. Write about 30 queries the way you'd type them, label each with the session you'd want back, and it scores every mode on Recall@k and MRR. Run it again after any change.

```bash
# 1. Generate a template from your actual sessions
./venv/bin/python eval/make_queryset.py

# 2. Edit eval/queries.jsonl: replace each TODO with a query you'd type. Keep the session_id from the template (it's a real session).

# 3. Run the eval
./venv/bin/python eval/run_eval.py --save

# It prints R@1, R@5, R@10, MRR and the missed queries for each mode, and saves
# them to eval/results/<timestamp>.json to compare with the next run.
```

See [`eval/README.md`](eval/README.md) for the full workflow and [`eval/queries.example.jsonl`](eval/queries.example.jsonl) for the format. An example results file is at [`eval/results.example.json`](eval/results.example.json).

## Performance

On 9,145 session files (125,062 chunks) and 27 hand-written queries:

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR |
|------|---------:|---------:|----------:|----:|
| vector (nomic-embed-text-v1.5) | 0.741 | 0.889 | 0.889 | 0.802 |
| fts | 0.630 | 0.852 | 0.889 | 0.720 |
| hybrid | 0.704 | 0.889 | 0.926 | 0.788 |
| **rerank (bge-reranker-v2-m3)** | **0.815** | **0.926** | **0.926** | **0.864** |

### Embedder A/B: bge-m3 vs nomic-embed-text-v1.5

I kept nomic. bge-m3 is 4× larger (568M vs 137M params) and stores 1024 dimensions against 768. At rerank it ties on recall and loses by 0.018 MRR, and at vector-only it's worse. The [full write-up](experiments/notes/2026-05-28-bge-m3-vs-nomic.md) has every mode.

## What doesn't work yet

- **Topics spread over many sessions.** When you've talked about the same thing in 5 different ways across 20 sessions, a query can miss because no single chunk matches it. Both embedders I tested miss the same queries here. Searching session summaries first would probably help.
- **Moving an index.** There's no sync between machines. To search from a second one, index there too, or run `mneme_server.py` on the first and search it over HTTP (see below).
- **Changing the embedder.** A new dimension (768 to 1024, say) needs `index --full`. `experiments/embedder_ab.py` tries one out in its own directory and leaves your index alone.

## CLI reference

```bash
# Index
./venv/bin/python -m mneme.cli index                  # incremental (default)
./venv/bin/python -m mneme.cli index --full           # full reindex
./venv/bin/python -m mneme.cli index --path PATH      # specific source

# Search
./venv/bin/python -m mneme.cli search "query"                   # vector, top 5 sessions
./venv/bin/python -m mneme.cli search "query" --sessions 10     # more sessions
./venv/bin/python -m mneme.cli search "query" --mode rerank     # slower, better order
./venv/bin/python -m mneme.cli search "query" --raw             # individual chunks

# Stats
./venv/bin/python -m mneme.cli stats
```

## Search from other machines

`mneme_server.py` serves the index over HTTP. It has no login, and an answer can hold anything you ever said to Claude Code, so it listens on this machine only unless you pass `--host`. Use an address on a private network you trust.

```bash
./venv/bin/python mneme_server.py                    # http://127.0.0.1:6336
curl -s localhost:6336/search -H 'content-type: application/json' -d '{"query": "that database migration"}'
```

To index sessions copied from several machines, add one entry per machine under `sources` in `config.yaml`. Each result then shows the `name` it came from, and `"host": "<name>"` in a request searches only that one.

## Claude Code skill

To search from inside Claude Code, add a skill that calls the CLI:

```bash
mkdir -p ~/.claude/skills/mneme
```

`~/.claude/skills/mneme/SKILL.md`:

```markdown
---
name: mneme
description: Search past Claude Code sessions semantically. Use when the user
  asks about previous work, past sessions, what was discussed before, or needs
  to recall context from earlier conversations.
---

When the user wants to recall past work, run:

    bash ~/.claude/skills/mneme/search.sh "<their query>"

Return the top sessions verbatim.
```

`~/.claude/skills/mneme/search.sh`:

```bash
#!/bin/bash
cd /path/to/mneme && ./venv/bin/python -m mneme.cli search "$1" --sessions "${2:-5}" --mode rerank
```

Then ask Claude things like "what did we work on with X" or "find the session where Y".

## Requirements

- Python 3.10+
- Disk for the models: 0.5 GB for the embedder, plus 2.3 GB if you use rerank
- ~1 GB per ~10k indexed chunks for the LanceDB store
- Apple Silicon (MPS) or CUDA recommended for indexing speed; CPU works fine for search

### Dependencies

`lancedb`, `sentence-transformers`, `pyyaml`, `tqdm`, and `fastapi` with `uvicorn` for the server. See `requirements.txt`.

## Project structure

```
mneme/
├── mneme/                  # Python package
│   ├── cli.py              # Command-line entry point
│   ├── parser.py           # JSONL parsing
│   ├── embeddings.py       # sentence-transformers wrapper
│   ├── indexer.py          # LanceDB write path
│   ├── search.py           # Query interface
│   ├── rerank.py           # Cross-encoder reranking
│   └── config.py           # YAML config + path expansion
├── mneme_server.py         # Optional HTTP server
├── tests/                  # python -m unittest discover tests
├── eval/                   # Eval harness, see eval/README.md
│   ├── make_queryset.py    # Generate a queryset template
│   ├── run_eval.py         # Run + score
│   ├── queries.example.jsonl
│   ├── results.example.json
│   ├── README.md
│   └── BENCHMARK.md        # Latest numbers
├── experiments/            # A/B harness for swappable components
│   ├── embedder_ab.py      # Compares two embedders on the same sessions
│   └── notes/              # Write-ups, e.g. bge-m3 vs nomic
├── docs/
│   ├── PRD.md              # Original requirements, December 2025
│   ├── TECHNICAL_DESIGN.md # Original design, December 2025
│   └── JSONL_FORMAT.md     # Session file format reference
├── config.example.yaml     # Copy to config.yaml and edit
├── requirements.txt
└── README.md
```

## Contributing

PRs welcome.

1. **Bring an eval number.** If X is better, show the difference between two `eval/results/` files.
2. **Keep your queries private.** `eval/queries.jsonl` is gitignored because it names your sessions. To share a benchmark, write queries that don't show what you've been working on.

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgments

- [LanceDB](https://lancedb.com/) for the local vector + FTS store.
- [Nomic](https://nomic.ai/) for `nomic-embed-text-v1.5`.
- [BAAI](https://www.baai.ac.cn/) for `bge-reranker-v2-m3`.
