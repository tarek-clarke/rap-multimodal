import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from rap.media import compare, frame_input, prepare


class Media(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.path = self.root/"pilot.jsonl"
        (self.root/"a.png").write_bytes(b"\x89PNG\r\n\x1a\nmock")
        meta = dict(game="test-game", task="contact", source="fixture")
        window = dict(meta, kind="window", split="test", start_ms=0, end_ms=500, label=1)
        signal = dict(meta, time_ms=1, available_ms=2, quality=.9)
        self.rows = [window, dict(signal, kind="transcript", text="a hit"),
                     dict(signal, kind="frame", file="a.png"),
                     dict(window, game="training", split="train"),
                     dict(signal, game="training", kind="transcript", text="private")]
        self.path.write_text("\n".join(map(json.dumps, self.rows)))

    def test_permissions(self):
        with self.assertRaises(PermissionError):
            compare(self.root, self.path, None, "key")
        with self.assertRaises(ValueError):
            frame_input(self.root, "../outside.png")
        self.path.write_text("\n".join(json.dumps(dict(r, task="goal")) for r in self.rows))
        with self.assertRaises(ValueError):
            prepare(self.path)

    @patch("rap.media.request_embeddings")
    def test_routes(self, request):
        def response(model, key, body):
            self.assertNotIn("private", json.dumps(body))
            self.assertNotIn("test-game", json.dumps(body))
            return [[1., 0.] * 512, [0., 1.] * 512], {}
        request.side_effect = response
        local = Mock()
        local.encode.return_value.tolist.return_value = [[1,0], [0,1], [1,0]]
        with patch("rap.media.replay") as replay:
            compare(self.root, self.path, local, "key", True)
            self.assertEqual(replay.call_count, 6)
        self.assertEqual(request.call_count, 4)
        self.assertEqual(len(list(self.root.glob("*/embedding.json"))), 6)
        for path in self.root.glob("*/signals.jsonl"):
            self.assertNotIn("training", path.read_text())
            self.assertNotIn("a hit", path.read_text())
            self.assertEqual("video" in path.read_text(), not path.parent.name.endswith("-text"))
