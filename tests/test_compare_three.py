import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from eval.compare_three import main, run
from eval.economy_audit import batch_audit
from tests.test_economy_audit import request
from tests.test_release_gate import write


def response(blob, ids, *, dim, images):
    rejected = (0, 1, 2) if dim else ()
    result = request(0, 2, 2, 2, rejected=rejected)["result"]
    for row, pid in zip(result["results"], ids):
        row.update(pid=pid, images=["never-save-portraits"])
    for stage, pid in zip(result["trace"][1:], ids):
        stage["pid"] = pid
    return result


class CompareThreeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.faces = self.root / "faces"
        self.faces.mkdir()
        self.out = self.root / "new"
        self.replay = self.root / "private.jsonl"
        self.sizes = self.root / "sizes.csv"
        self.sizes.touch()
        self.cases = [dict(face="first.jpg", pid="4", dim=False),
                      dict(face="second.jpg", pid="1", dim=True,
                           result=dict(results=[dict(passed=False)]))]
        for row in self.cases:
            (self.faces / row["face"]).write_bytes(b"private-input")
        write(self.replay, self.cases)
        self.factory = Mock()
        self.engine = self.factory.return_value
        self.engine.frames = dict.fromkeys("7432105")
        self.engine.run.side_effect = response
        self.enterContext(patch.dict(sys.modules, {"tryon.engine": Mock(Engine=self.factory)}))

    def execute(self):
        return run(self.faces, self.replay, self.out, self.root, self.sizes)

    def test_cli_keeps_primary_dim_retakes_and_uses_disjoint_secondary_products(self):
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main(["--faces", str(self.faces), "--replay", str(self.replay),
                                   "--sizes", str(self.sizes), "--out", str(self.out)]), 0)
        self.factory.assert_called_once_with(Path("../datasets/tryon"), [self.sizes],
                                             economy=True, product_memory_path=self.out / "product-memory.sqlite3")
        self.engine.warmup.assert_called_once_with()
        self.assertEqual([c.args[1] for c in self.engine.run.call_args_list],
                         [["4", "0", "2"], ["1", "3", "5"]])
        self.assertEqual([c.kwargs for c in self.engine.run.call_args_list],
                         [dict(dim=False, images=False), dict(dim=True, images=False)])
        report = json.loads(stream.getvalue())
        self.assertEqual(report, json.loads((self.out / "summary.json").read_text()))
        self.assertNotIn(".jpg", stream.getvalue())
        self.assertEqual(report["attempted_sets"], 6)
        self.assertEqual(report["unique_products"], 6)
        self.assertEqual(report["delivered_sets"], 3)
        self.assertEqual(report["primary_delivered"], 1)
        self.assertEqual(batch_audit([self.out])["marginal"]["paise_per_delivery"], 4)
        raw = (self.out / "pairs.jsonl").read_text()
        self.assertNotIn("never-save-portraits", raw)
        self.assertNotIn("private-input", raw)
        self.assertEqual([json.loads(line)["face"] for line in raw.splitlines()],
                         ["first.jpg", "second.jpg"])
        with self.assertRaisesRegex(ValueError, "empty output"):
            self.execute()
        self.assertEqual(self.factory.call_count, 1)

    def test_rejects_unusable_manifest_before_starting_engine(self):
        (self.root / "outside.jpg").touch()
        for change in (dict(dim=1), dict(face="../outside.jpg"), dict(face="missing.jpg"),
                       dict(face="first.jpg"), dict(pid="4")):
            write(self.replay, [self.cases[0], self.cases[1] | change])
            with self.assertRaisesRegex(ValueError, "line 2"):
                self.execute()
        write(self.replay, [])
        with self.assertRaisesRegex(ValueError, "Empty replay"):
            self.execute()
        self.factory.assert_not_called()

    def test_insufficient_or_wrong_catalogue_does_not_drop_cases(self):
        for ids in ("01234", "0123567"):
            self.engine.frames = dict.fromkeys(ids)
            with self.assertRaisesRegex(ValueError, "Catalogue"):
                self.execute()
        self.engine.run.assert_not_called()

    def test_partial_response_does_not_publish_success_only_log(self):
        self.engine.run.side_effect = [response(b"", ["4", "0", "2"], dim=False, images=False),
                                       dict(results=[])]
        with self.assertRaisesRegex(ValueError, "line 2"):
            self.execute()
        self.assertFalse((self.out / "pairs.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
