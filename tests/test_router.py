import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rap.__main__ import run
from rap.router import Router, features, gate, oracle


def dataset(channel, scores):
    rows = []
    for i, p in enumerate(scores):
        game = "a" if i < 2 else "b"
        base = dict(source="fixture", game=game, task="contact")
        rows.append(dict(base, kind="window", start_ms=i*100, end_ms=i*100+100,
                         label=i%2, split="train" if i < 2 else "test"))
        rows.append(dict(base, kind="signal", channel=channel, time_ms=i*100,
                         available_ms=i*100, quality=.9, score=p))
    return "\n".join(map(json.dumps, rows)).encode()


class Dispatch(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = Path(d.name)
        self.raw = dataset("tracking", [.1,.9,.1,.9])
        (root/"base").write_bytes(self.raw)
        (root/"a").write_bytes(dataset("video", [.1,.1,.1,.1]))
        (root/"b").write_bytes(dataset("commentary", [.9,.9,.9,.9]))
        self.args = SimpleNamespace(input=root/"base", out=root/"result", step=100,
            targets=["tracking"], seed=42, budget_ms=0, delay_ms=2000,
            candidate=[f"a={root/'a'}", f"b={root/'b'}"])

    def test_gate(self):
        e = dict(video=(.9,.9), tracking=(.9,.9), commentary=(.9,.9))
        self.assertAlmostEqual(gate(e), .9)
        self.assertIsNone(gate(dict(e, video=(.1,.9))))
        self.assertEqual(len(features({})), 10)
        self.assertEqual(oracle({"cheap":.6,"costly":.99},1)[0], "cheap")
        router = Router(self.raw, self.args)
        with patch.object(router, "evaluate", side_effect=AssertionError):
            self.assertEqual(router.dispatch(e, ("b",200,300), (), "clean")[2], [])
        self.assertEqual(router.dispatch({}, ("b",200,300), ["video","commentary"], "drop")[1],
                         "abstain")

    def test_replay(self):
        run(self.args)
        out = self.args.out
        audit = [json.loads(r) for r in (out/"oracle.train.jsonl").read_text().splitlines()]
        self.assertEqual({r["game"] for r in audit}, {"a"})
        predictions = [json.loads(r) for r in (out/"decisions.jsonl").read_text().splitlines()]
        self.assertEqual({r["game"] for r in predictions}, {"b"})
        self.assertEqual(len([r for r in predictions if r["policy"]=="rap"]), 10)

    @patch("rap.selection.read_key", return_value="mock")
    @patch("rap.selection.rank_documents", side_effect=lambda *a: dict(scores=[.1,.9,.1], request_ns=10))
    def test_selection(self, api, key):
        a = self.args
        a.candidate = []
        for name, scores in [("near",[.1]*4), ("crossing",[.9]*4), ("sustained",[.1]*4)]:
            path = a.input.parent/name
            rows = dataset("tracking", scores).replace(b"contact", b"zone_entry").splitlines()
            if name == "crossing":
                del rows[5]  # first test window lacks a valid pair
            path.write_bytes(b"\n".join(rows))
            a.candidate.append(f"{name}={path}")
        a.input = a.input.parent/"near"
        a.rerank_router = "both"
        a.cohere_key_file = a.input.parent/"key"
        a.allow_routing_upload = False
        a.max_router_calls = 1
        with self.assertRaisesRegex(ValueError, "allow-routing"):
            run(a)
        a.out = a.out.parent/"limited"
        a.allow_routing_upload = True
        with self.assertRaisesRegex(ValueError, "max-router"):
            run(a)
        api.assert_not_called()
        a.out = a.out.parent/"full"
        a.max_router_calls = 6
        run(a)
        self.assertEqual(api.call_count, 6)
        records = [json.loads(r) for r in (a.out/"decisions.jsonl").read_text().splitlines()]
        for tier in ("fast","pro"):
            rows = [r for r in records if r["policy"] == "rap-rerank-"+tier]
            self.assertEqual(len(rows), 10)
            clean = [r for r in rows if r["fault"] == "clean"]
            self.assertEqual([r["route"] for r in clean], ["near","crossing"])
            self.assertEqual(clean[0]["attempts"], ["crossing","near"])
            self.assertTrue(all(r["route"] == "abstain" for r in rows if r["fault"] == "drop"))

    def test_reject_misalignment(self):
        (self.args.input.parent/"b").write_bytes(dataset("video", [.1,.2,.3]))
        with self.assertRaisesRegex(ValueError, "mismatched"):
            Router(self.raw, self.args)

    def test_aer(self):
        from rap.aer import circuit
        qc, _, theta = circuit()
        self.assertEqual((qc.num_qubits, len(theta), qc.count_ops()["cx"]), (13,26,20))
        self.args.aer = True
        self.args.aer_device = "CPU"
        self.args.aer_maxiter = 28
        self.args.aer_shots = 384
        run(self.args)
        rows = [json.loads(r) for r in (self.args.out/"decisions.jsonl").read_text().splitlines()]
        votes = [sum(r["aer"]["votes"]) for r in rows if r["policy"] == "rap-aer"]
        self.assertEqual(votes, [384]*10)
