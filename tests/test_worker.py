import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from rap.contact import matched_tracks
from rap.models import answer, private_vector, MODELS
from rap.worker import process


class Worker(unittest.TestCase):
    def test_decisions(self):
        self.assertEqual(answer("YES."), 1)
        self.assertEqual(answer("no"), 0)
        self.assertIsNone(answer("unknown"))
        with self.assertRaises(ValueError):
            answer("probably")
        track = dict(source="fixture", game="g", task="contact", time_ms=0,
                     available_ms=0, quality=1, people=[
                         dict(id=i, box=[0,0,2,2], confidence=.8) for i in (1,2)])
        self.assertIsNone(matched_tracks(track, (1,3)))
        self.assertEqual(matched_tracks(track, (1,2))["quality"], .8)

    @patch("rap.models.build_opener")
    def test_loopback(self, opener):
        reply = opener.return_value.open.return_value.__enter__.return_value
        reply.read.return_value = json.dumps({"embeddings":{"float":[[1]*1024]}})
        for name in ("private-fast", "private-pro"):
            self.assertEqual(len(private_vector(MODELS[name], 8000, {}, "search_query")), 1024)
            req = opener.return_value.open.call_args.args[0]
            self.assertEqual(req.full_url, "http://127.0.0.1:8000/v2/embed")
        reply.read.return_value = json.dumps({"data":[{"embedding":[1]*1024}]})
        private_vector(MODELS["private-fast"], 8000, {"content":[]}, "search_query", "vllm")
        self.assertEqual(opener.return_value.open.call_args.args[0].full_url,
                         "http://127.0.0.1:8000/v1/embeddings")

    @patch("rap.worker.replay")
    def test_handoff(self, replay):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (8,8)).save(root/"a.png")
            (root/"sound.wav").write_bytes(b"stub")
            meta = dict(game="g", task="contact", source="fixture")
            signal = dict(meta, time_ms=0, available_ms=5, quality=.8)
            rows = [dict(meta, kind="window", start_ms=0, end_ms=10, split="test", label=0),
                    dict(signal, kind="frame", file="a.png"),
                    dict(signal, kind="audio", file="sound.wav")]
            path = root/"input"
            path.write_text("\n".join(map(json.dumps, rows)))
            for model in ["whisper", *[m for m in MODELS if m != "whisper"]]:
                folder = root/model
                folder.mkdir()
                args = SimpleNamespace(model=model, out=folder, media_root=root,
                                       input=path, forest=False)
                infer = Mock(return_value={"whisper":"collision","tracks":[]}.get(model, .8))
                process(args, infer)
                if model == "whisper":
                    path = folder/"transcribed.jsonl"
                elif model != "tracks":
                    self.assertNotIn("collision", (folder/"signals.jsonl").read_text())
                self.assertTrue(infer.called)

    def test_train_only(self):
        from rap.forest import fit
        meta = dict(source="fixture", task="contact")
        rows = []
        for g, split in [("a","train"), ("b","test")]:
            rows.append(dict(meta, game=g, kind="window", split=split, start_ms=0, end_ms=5, label=1))
            for c,p in [("tracking",.9),("video",.1)]:
                rows.append(dict(meta, game=g, kind="signal", time_ms=0, available_ms=0,
                                 channel=c, quality=1., score=p))
        router = fit("\n".join(map(json.dumps, rows)).encode(), 42, 0)
        self.assertEqual(router({}), (None, "missing"))
        self.assertEqual(router({"video": (.2,.8)}), (.2,"video"))
