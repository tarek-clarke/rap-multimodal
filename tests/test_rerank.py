import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from rap.rerank import execute


class Rerank(unittest.TestCase):
    @patch("rap.rerank.replay")
    @patch("rap.rerank.build_opener")
    def test_private_and_capped(self, opener, replay):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            key = root/"key"
            key.write_text("dummy")
            key.chmod(0o600)
            args = SimpleNamespace(input=root/"data", cohere_key_file=key, tier="both",
                                   allow_text_upload=False, max_calls=1, out=root/"out")
            rows = []
            for game in ("train","test"):
                meta = dict(game=game, source="fixture", task="contact")
                rows.append(dict(meta, kind="window", split=game, start_ms=0, end_ms=50, label=0))
                for i, text in enumerate((game,game,"late")):
                    rows.append(dict(meta,kind="transcript",text=text,time_ms=i,
                                     available_ms=99 if i==2 else i,quality=.9))
            args.input.write_text("\n".join(map(json.dumps,rows)))
            with self.assertRaises(PermissionError):
                execute(args)
            args.allow_text_upload = True
            with self.assertRaises(ValueError):
                execute(args)
            opener.assert_not_called()
            args.max_calls = 2
            op = opener.return_value.open
            op.return_value.__enter__.return_value.read.return_value = json.dumps(
                {"results":[{"index":1,"relevance_score":.8},{"index":0,"relevance_score":.2}]})
            execute(args)
            self.assertEqual(op.call_count,2)
            self.assertEqual(replay.call_count,2)
            for call in op.call_args_list:
                payload = json.loads(call.args[0].data)
                self.assertEqual(payload["query"],"test")
                self.assertEqual(set(payload), {"model","query","documents","top_n"})
            for file in args.out.glob("*/signals.jsonl"):
                records = list(map(json.loads,file.read_text().splitlines()))
                self.assertEqual(len(records),3)
                self.assertAlmostEqual(records[1]["score"],.2)
