# CLAUDE.md

Guidance for Claude Code when working in this repository.

If `.claude/CONTINUITY.md` exists in your checkout, read it first. It's the local session cursor and isn't tracked.

## What this is

Mneme is semantic search over Claude Code session history. It indexes JSONL session files into a LanceDB vector database and answers questions like "what did we work on with LanceDB?". One index can hold sessions from several machines: each entry under `sources` in `config.yaml` has a `name`, and every chunk carries it as `host`.

```
session files ─▶ parser ─▶ embedder ─▶ LanceDB ─▶ search ─▶ CLI, or mneme_server.py over HTTP
```

## Files

| File | Purpose |
|------|---------|
| `mneme/parser.py` | Parse JSONL, extract summaries and user and assistant text |
| `mneme/embeddings.py` | Embed text with nomic-embed-text-v1.5 |
| `mneme/indexer.py` | Write to LanceDB (`SessionVectorDB`), track file mtimes |
| `mneme/search.py` | The four search modes, recency, grouping by session |
| `mneme/rerank.py` | Cross-encoder reranking |
| `mneme/cli.py` | `index`, `search`, `stats` |
| `mneme/config.py` | YAML config with path expansion |
| `mneme_server.py` | Optional HTTP API |

## Commands

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp config.example.yaml config.yaml

./venv/bin/python -m mneme.cli index          # Incremental index
./venv/bin/python -m mneme.cli index --full   # Full reindex
./venv/bin/python -m mneme.cli search "query" # Search sessions
./venv/bin/python -m mneme.cli stats          # Show index stats

./venv/bin/python -m unittest discover tests  # Tests, no model download
```

## JSONL parsing rules

**Index these:**
- `type: "summary"`: `record['summary']`
- `type: "user"`: `record['message']['content']`, the text only
- `type: "assistant"`: `block['text']` where `block['type'] == 'text'`

**Skip these:**
- `type: "file-history-snapshot"`
- `type: "assistant"` blocks of type `thinking` or `tool_use`
- `type: "user"` tool results

## Design decisions

- **nomic-embed-text-v1.5** embeddings (768 dim). Leave `device` unset in the config to pick mps, cuda or cpu automatically.
- **Incremental indexing** by file mtime.
- **Content limits:** min 20 chars, max 2000 chars.
- **`batch_size: 2000`, and it must stay large.** Each batch is also one LanceDB append, and each append writes a manifest listing every earlier fragment, so a small value is quadratic in table size. On 52,611 files, batch 100 gave 2.41 files/sec and a 5h31m ETA; batch 2000 gave ~29.6 files/sec and ~30 min.
- **A required source that is missing or empty is a hard failure** (`SourceError`, exit 1), so a machine can't drop out of the index unnoticed.
- **The server has no login.** It listens on 127.0.0.1 unless `--host` is given.

## Docs

- `docs/JSONL_FORMAT.md`: session file format reference
- `docs/PRD.md`, `docs/TECHNICAL_DESIGN.md`: the original plan from December 2025. The code has moved on since.
