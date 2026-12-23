import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from rap.__main__ import demo, run
from rap.contact import convert, proximity
from rap.core import Signal, align, load, metrics, predict


class Replay(unittest.TestCase):
    def test_deadline(self):
        signals = [Signal("video", 0, 10, .9, 1), Signal("video", 9, 11, .1, 1)]
        self.assertEqual(align(signals, 10), {"video": (.9, 1)})
        self.assertEqual(align(signals, 10, ["video"], "delay"), {})

    def test_silent_fault(self):
        s = [Signal("video", 0, 0, .25, .8)]
        self.assertEqual(align(s, 1, ["video"], "invert")["video"], (.75, .8))
        self.assertEqual(align(s, 1, ["video"], "drop"), {})

    def test_routes(self):
        self.assertEqual(predict("adaptive", {}), (None, "missing"))
        e = {"tracking": (.1, 1), "video": (.9, 1)}
        self.assertEqual(predict("adaptive", e), (None, "uncertain"))
        self.assertEqual(predict("adaptive", {"commentary": (.9, 1)})[1], "fusion")
        self.assertEqual(predict("adaptive", {"video": (.8, 1)})[1], "local")

    def test_missed_positive(self):
        m = metrics([dict(label=1, prediction=p, route="test") for p in [1,None]])
        self.assertEqual(m["recall"], .5)
        self.assertEqual(m["coverage"], .5)
        self.assertEqual(m["selective_accuracy"], 1)

    def test_grouping(self):
        w = dict(kind="window", start_ms=0, end_ms=20, label=1, game="g",
                 source="fixture", task="contact", split="test")
        for change in [dict(split="train", start_ms=20, end_ms=40),
                       dict(start_ms=5), dict(source="observed"), dict(label=2)]:
            with self.assertRaises(ValueError):
                load((json.dumps(w)+"\n"+json.dumps(dict(w, **change))).encode())

    def test_pair(self):
        self.assertEqual(proximity("xy_m", [0,0], [0,1]), ("tracking", .5))
        self.assertEqual(proximity("boxes", [0,0,2,2], [3,0,1,1]), ("video", 0))
        with self.assertRaises(ValueError):
            proximity("boxes", [0,0,-1,2], [3,0,1,1])
        row = convert(dict(game="g", source="fixture", task="contact", time_ms=0,
                           available_ms=1, quality=1, kind="boxes", a=[0,0,2,2],
                           b=[0,0,1,1], label=0))
        self.assertNotIn("label", row)
        self.assertEqual(row["score"], 1)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(input=Path(d)/"data", out=Path(d)/"a",
                                   targets=["video"], seed=42, delay_ms=2000,
                                   budget_ms=0, step=50)
            demo(args.input)
            run(args)
            stats = json.loads((args.out/"summary.json").read_text())
            self.assertEqual(len(stats), 45)
            self.assertEqual(stats[10]["coverage"], 0)
            self.assertEqual(stats[10]["abstain_pos"], stats[0]["tp"]+stats[0]["fn"])
            self.assertEqual(stats[5]["selected"], stats[15]["selected"])
            with self.assertRaises(FileExistsError):
                run(args)
            args.out = Path(d)/"b"
            run(args)
            def stable(rows):
                return [{k:v for k,v in r.items() if not k.startswith("latency_")} for r in rows]
            self.assertEqual(stable(stats), stable(json.loads((args.out/"summary.json").read_text())))
