"""Reject incomplete search labels while keeping old shards auditable."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from hasami_learn.nnue import data
from shogi import create_game
from shogi.native_search import NativeSearch, available


class SearchLabelTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        game = create_game()
        self.addCleanup(game.close)
        self.record = data.Record(game.position, 8, 1, 30, game.legal_actions()[0], 0, 0, 66)

    def legacy_shard(self):
        """Construct historical depth-zero bytes without using a guarded writer."""
        path = self.base / "legacy.hlnn1"
        records = [self.record, replace(self.record, depth=0, score=0),
                   replace(self.record, depth=0, score=23)]
        path.write_bytes(data.HEADER.pack(data.MAGIC, 1, data.RECORD.size)
                         + b"".join(record.pack() for record in records))
        manifest = dict(format="hlnn1", version=1, record_size=data.RECORD.size,
                        records=3, games=1, bytes=path.stat().st_size, sha256=data.digest_file(path))
        Path(str(path) + ".json").write_text(json.dumps(manifest))
        return path

    def test_python_writer_rejects_depth_zero_without_publishing_sidecar(self):
        path = self.base / "rejected.hlnn1"
        with self.assertRaisesRegex(ValueError, "depth.*0|completed.*iteration"):
            data.write_shard(path, [self.record, replace(self.record, depth=0)])
        self.assertFalse(Path(str(path) + ".json").exists())
        self.assertEqual(path.stat().st_size, data.HEADER.size + data.RECORD.size)

    def test_audit_counts_depth_zero_and_preserves_legacy_bytes(self):
        path = self.legacy_shard()
        before = path.read_bytes(), Path(str(path) + ".json").read_bytes()
        self.assertEqual([r.depth for r in data.read_shard(path)], [1, 0, 0])
        self.assertEqual(data.count_depth_zero(path), 2)
        self.assertEqual((path.read_bytes(), Path(str(path) + ".json").read_bytes()), before)
        clean = self.base / "clean.hlnn1"
        data.write_shard(clean, [self.record])
        self.assertEqual(data.count_depth_zero(clean), 0)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            data.count_depth_zero(path)

    @unittest.skipUnless(available(), "Native shogi library is unavailable")
    def test_native_writer_rejects_depth_zero_but_reader_accepts_legacy(self):
        path = self.legacy_shard()
        destination = self.base / "rejected-native.hlnn1"
        with NativeSearch(hash_mb=1) as search:
            status = search._lib.ss_data_roundtrip(str(path).encode(), str(destination).encode())
            with self.assertRaisesRegex(ValueError, "depth.*0|completed.*iteration"):
                search._check(status)
        self.assertFalse(Path(str(destination) + ".json").exists())
