import csv
import json
from pathlib import Path
import tempfile
import unittest

from rap.game_events import evaluate, geometry, labels, tags


class GameEvents(unittest.TestCase):
    def test_flags(self):
        for flag in ("t","1"):
            names = list(tags(dict(Event="Goal", Detail_1="Snapshot", Detail_2="On Net",
                                   Detail_3=flag, Detail_4="f")))
            self.assertIn("Traffic", names)
            self.assertIn("Shot attempt", names)
            self.assertNotIn("Shot", names)

    def test_reconstruction(self):
        rows, events = [], []
        for split in ("train","test"):
            for idx in range(4):
                pts = {"Puck":[(idx,0)], "Home":[(0,1)]} if idx != 3 else {}
                meta = dict(split=split, game=split, regulation_window=idx)
                rows.append(dict(meta, channels=geometry(pts)))
                for name in (["Play","Zone Entry"],["Incomplete Play"],["Play","Play"],[])[idx]:
                    events.append(dict(meta,event=dict(Event=name, Detail_1="Direct")))
        events.append(dict(meta, regulation_window=None, event=dict(Event="Takeaway")))
        truth, counts = labels(events)
        self.assertEqual(truth["test",0]["Zone Entry"],1)
        self.assertEqual(counts["excluded"]["Takeaway"],1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in (("geometry",rows), ("events",events)):
                (root/f"{name}.jsonl").write_text("\n".join(map(json.dumps,data)))
            evaluate(root,root/"out")
            with (root/"out/scores.csv").open() as f:
                records = list(csv.DictReader(f))
            for task,n,coverage in (("Single pass completed",2,1),("Play",4,.75),("Goal",4,0)):
                scores = [r for r in records if r["task"] == task]
                self.assertEqual(len(scores),3)
                self.assertTrue(all(int(r["n"])==n and float(r["coverage"])==coverage for r in scores))
