"""Tests that need no model download: a stand-in embedder, a real LanceDB.

Run: ./venv/bin/python -m unittest discover tests
"""
import argparse
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mneme import cli, indexer, search  # noqa: E402
from mneme.parser import SessionChunk, parse_session_file  # noqa: E402

DIM = 8


class FakeEmbedder:
    """Vectors from the letters of the text, so tests are deterministic."""

    def __init__(self, *args, **kwargs):
        pass

    def embed(self, texts):
        return np.array([self.embed_query(t) for t in texts], dtype="float32")

    def embed_query(self, text):
        v = np.ones(DIM, dtype="float32")
        for ch in text.lower():
            v[ord(ch) % DIM] += 1
        return v


def user(text, session="s1", ts="2026-01-02T03:04:05Z"):
    return json.dumps({"type": "user", "sessionId": session, "timestamp": ts,
                       "message": {"role": "user", "content": text}})


class ParserTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.file = Path(self.dir.name) / "s1.jsonl"

    def parse(self):
        return list(parse_session_file(str(self.file)))

    def test_odd_records_do_not_lose_the_file(self):
        self.file.write_text("\n".join([
            "[1, 2]", '"text"', "{broken", '{"type": "user", "message": null}',
            '{"type": "assistant", "message": null}', user("a question long enough to keep")]))
        self.assertEqual([c.chunk_type for c in self.parse()], ["user"])

    def test_bad_bytes_do_not_lose_the_file(self):
        self.file.write_bytes(b'{"type": "x", "v": "\xff\xfe"}\n' + user("a question long enough to keep").encode())
        self.assertEqual(len(self.parse()), 1)

    def test_summary_is_dated_by_its_file(self):
        self.file.write_text(json.dumps({"type": "summary", "summary": "Moved the build to a new runner"}))
        old = datetime(2025, 3, 1, tzinfo=timezone.utc).timestamp()
        os.utime(self.file, (old, old))
        self.assertEqual(self.parse()[0].timestamp, datetime(2025, 3, 1, tzinfo=timezone.utc))

    def test_missing_timestamp_is_utc(self):
        self.file.write_text(user("a question long enough to keep", ts=None))
        ts = self.parse()[0].timestamp
        self.assertIsNotNone(ts.tzinfo)
        self.assertLess(abs(datetime.now(timezone.utc) - ts), timedelta(minutes=1))


class IndexCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        root = Path(self.dir.name)
        self.sessions = root / "it's here" / "-Users-you-app"
        self.sessions.mkdir(parents=True)
        self.config = root / "config.yaml"
        self.db_path = root / "data" / "lance"
        self.config.write_text(yaml.safe_dump({
            "sources": [{"path": str(self.sessions.parent), "name": "local"}],
            "vectordb": {"path": str(self.db_path)},
            "embeddings": {"model": "fake", "dimension": DIM},
        }))
        for module in (indexer, search):
            p = mock.patch.object(module, "EmbeddingModel", FakeEmbedder)
            p.start()
            self.addCleanup(p.stop)
        search._get_embedder.cache_clear()

    def index(self, **kw):
        indexer.run_indexer(config_path=str(self.config), **kw)

    def rows(self):
        table = indexer.SessionVectorDB(str(self.db_path), dimension=DIM).table
        return sorted(r["content"] for r in table.to_arrow().to_pylist())

    def write(self, *texts, name="s1", mtime=None):
        f = self.sessions / f"{name}.jsonl"
        f.write_text("\n".join(user(t, session=name) for t in texts))
        if mtime:
            os.utime(f, (mtime, mtime))
        return f


class IndexTest(IndexCase):
    def test_changed_file_replaces_its_chunks(self):
        self.write("the first version of the message", mtime=1000)
        self.index()
        self.write("the second version of the message", mtime=2000)
        self.index()
        self.assertEqual(self.rows(), ["the second version of the message"])

    def test_file_with_nothing_left_drops_its_chunks(self):
        self.write("the first version of the message", mtime=1000)
        self.write("another session that stays as it is", name="s2")
        self.index()
        self.write("short", mtime=2000)
        self.index()
        self.assertEqual(self.rows(), ["another session that stays as it is"])

    def test_session_that_grows_while_indexing_is_picked_up_next_run(self):
        f = self.write("the first message of the session", mtime=1000)
        real = indexer.parse_session_file

        def parse_then_grow(*args, **kwargs):
            chunks = list(real(*args, **kwargs))
            with open(f, "a") as fh:
                fh.write("\n" + user("the message that arrived late"))
            os.utime(f, (2000, 2000))
            return chunks

        with mock.patch.object(indexer, "parse_session_file", parse_then_grow):
            self.index()
        self.index()
        self.assertIn("the message that arrived late", self.rows())

    def test_full_run_that_dies_is_not_recorded_as_indexed(self):
        self.write("the first message of the session")
        self.index()
        with mock.patch.object(indexer, "_index_batch", side_effect=RuntimeError("out of memory")):
            with self.assertRaises(RuntimeError):
                self.index(full=True)
        self.index()
        self.assertEqual(self.rows(), ["the first message of the session"])

    def test_stats_before_index_keeps_the_configured_dimension(self):
        cli.cmd_stats(argparse.Namespace(config=str(self.config)))
        self.write("the first message of the session")
        self.index()
        self.assertEqual(len(self.rows()), 1)

    def test_search_modes_and_host_filter(self):
        self.write("we moved the database to the new server")
        self.write("lunch plans for the team offsite", name="s2")
        self.index()
        for mode in ("vector", "fts", "hybrid"):
            got = search.search_and_group("moved the database", config_path=str(self.config), mode=mode, host="local")
            self.assertEqual(got[0].session_id, "s1", mode)
            self.assertEqual(search.search_and_group("moved the database", config_path=str(self.config),
                                                     mode=mode, host="other"), [], mode)

    def test_small_host_is_found_behind_a_large_one(self):
        chunks = [
            SessionChunk(f"big{i}", "f", "p", datetime.now(timezone.utc), "user", f"moved the database {i}", host="big")
            for i in range(300)] + [
            SessionChunk("small", "g", "p", datetime.now(timezone.utc), "user", "database notes", host="small")]
        db = indexer.SessionVectorDB(str(self.db_path), dimension=DIM)
        indexer._index_batch(chunks, FakeEmbedder(), db)
        db.create_fts_index()
        for mode in ("vector", "fts", "hybrid"):
            got = search.search_sessions("moved the database", limit=5, config_path=str(self.config), mode=mode, host="small")
            self.assertEqual([r.session_id for r in got], ["small"], mode)

    def test_chunks_with_the_same_start_get_their_own_id(self):
        now = datetime.now(timezone.utc)
        a, b = (SessionChunk("s1", "f", "p", now, "user", "x" * 100 + end) for end in ("one", "two"))
        self.assertNotEqual(indexer.generate_chunk_id(a), indexer.generate_chunk_id(b))


class ServerTest(IndexCase):
    """The HTTP front end, over the same index."""

    def setUp(self):
        super().setUp()
        import mneme_server
        self.server = mneme_server

    def test_listens_on_this_machine_by_default(self):
        with mock.patch.object(self.server.uvicorn, "run") as run, mock.patch.object(sys, "argv", ["mneme_server.py"]):
            self.server.main()
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")

    def test_health_counts_the_configured_sources(self):
        from mneme.config import load_config
        self.write("we moved the database to the new server")
        self.index()
        with mock.patch.object(self.server, "_config", load_config(str(self.config))):
            self.assertEqual(self.server._host_counts(), {"local": 1})


if __name__ == "__main__":
    unittest.main()
