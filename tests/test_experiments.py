from collections import Counter, defaultdict
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rap.experiments import recover, match, hidden, mcgill
from rap.hockey import tracks
from rap.tempuckey import annotations, evaluate


class Experiments(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_mask(self):
        a = SimpleNamespace(seed=42, rate=25, fault="burst", block=15)
        base = {i for i in range(500) if hidden(a,"g",i)}
        self.assertEqual(len(set(hidden(a,"g",i) for i in range(15))),1)
        a.rate = 50
        self.assertTrue(base < {i for i in range(500) if hidden(a,"g",i)})

    def test_frame(self):
        f = self.root/"sample.csv"
        f.write_text("id,period,time,type,team,Rink Location X (Feet),Rink Location Y (Feet)\n"
                     "g_1,1,20:00,Puck,,1,1\ng_1,1,20:00,Player,Home,2,2\n"
                     "g_2,1,20:00,Puck,,3,4\n")
        pts = defaultdict(lambda: defaultdict(list))
        rows = tracks([f], Counter(), pts, lambda p,k:k=="g_1")
        self.assertEqual(rows[0],[(2,3.)])
        self.assertNotIn("Home",pts[0])

    def test_mot(self):
        points = {3:(99,0),2:(2,0),1:(1,0)}
        self.assertEqual(list(recover(points,lambda i:i==3,"velocity",5))[0][-1],(3,0))
        d = self.root/"MOT_Challenge_Sytle_Label/test/a"
        d.mkdir(parents=True)
        (d/"gt.txt").write_text("3,1,1,1,2,2,1,1,1\n1,1,0,0,2,2,1,1,1\n")
        results = mcgill(SimpleNamespace(root=self.root,rate=100,seed=42,fault="drop",gap=5))
        self.assertEqual(results[0]["coverage"],0)
        self.assertIsNone(results[1]["rmse_px"])

    def test_box(self):
        b = (.5,.5,.1,.1)
        counts = defaultdict(lambda:[0,0,0])
        match([(0,b),(1,b)],[(0,.9,b),(0,.8,b)],counts)
        self.assertEqual(counts,{0:[1,1,0],1:[0,0,1]})

    def test_disjoint(self):
        (self.root/"annotations").mkdir()
        (self.root/"videos").mkdir()
        (self.root/"videos/a.mp4").touch()
        (self.root/"annotations/tempuckey_annotations_splits.csv").write_text(
            "video,beg_frame,end_frame,action\na.mp4,0,15,faceoff\nb.mp4,1,20,tripping\n")
        (self.root/"games.csv").write_text("game,video,split\ng,a.mp4,train\ng,b.mp4,test\n")
        with self.assertRaisesRegex(ValueError,"leakage"):
            annotations(self.root)

    def test_no_evidence(self):
        rows = [dict(split="train",video=[i,1],commentary=s,labels={s})
                for i,s in enumerate(("faceoff","tripping","neither"))]
        rows.append(dict(split="test",video=None,commentary=None,labels={"faceoff"}))
        results = evaluate(rows)
        self.assertEqual(len(results),8)
        self.assertTrue(all(r["coverage"]==0 for r in results))
