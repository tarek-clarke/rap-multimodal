import json
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from rap.lumi import HOSTED, PROMPTS, cloud, scores


class Embeddings(unittest.TestCase):
    def test_scores(self):
        vectors = [[1, 0], [0, 1]] + [[1, 0], [0, 1], [1, 1], [1, 1], [1, 1]]
        a, b, c, *_ = scores(vectors)
        self.assertGreater(a, .9)
        self.assertLess(b, .1)
        self.assertAlmostEqual(c, .5)
        with self.assertRaises(ValueError):
            scores(vectors[:-1])

    @patch("rap.lumi.urlopen")
    def test_cloud_payload(self, post):
        with TemporaryDirectory() as tmp:
            key = Path(tmp)/"key"
            key.write_text("dummy")
            key.chmod(0o644)
            with self.assertRaises(PermissionError):
                cloud(HOSTED[0], key)
            post.assert_not_called()
            key.chmod(0o600)
            post.return_value.__enter__.return_value.read.return_value = '{"embeddings":{"float":[]}}'
            for model in HOSTED:
                cloud(model, key)
                request = post.call_args.args[0]
                payload = json.loads(request.data)
                self.assertEqual(payload["texts"], list(PROMPTS))
                self.assertEqual(payload["model"], model)
                self.assertNotIn(b"dummy", request.data)
