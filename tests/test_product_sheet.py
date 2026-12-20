"""Product-only CPU review with synthetic catalogue images."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from eval import product_sheet


class ProductSheetTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.data, self.pairs, self.out = root/"catalogue", root/"pairs.jsonl", root/"review"
        self.front = self.data/"PID"/"90001"/"front.png"
        self.front.parent.mkdir(parents=True)
        img = np.full((300,760,3),255,np.uint8)
        for x in (203,557):
            cv.ellipse(img,(x,150),(160,119),0,0,360,(20,30,40),10)
        cv.line(img,(355,120),(405,120),(20,30,40),10)
        self.front.write_bytes(cv.imencode(".png",img)[1].tobytes())
        rows = []
        for pid, passed in [("90002",False), ("90001",True), ("90001",True)]:
            rows.append(dict(pid=pid,face="private.jpg",
                             result=dict(results=[dict(pid=pid,passed=passed)])))
        self.pairs.write_text("".join(json.dumps(row)+"\n" for row in rows))

    def cli(self, expected):
        with contextlib.redirect_stdout(io.StringIO()) as stdout, \
                contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = product_sheet.main(["--data",str(self.data),"--pairs",str(self.pairs),
                                       "--out",str(self.out)])
        self.assertEqual(code,expected)
        for token in ("90001","90002","private.jpg"):
            self.assertNotIn(token,stdout.getvalue()+stderr.getvalue())

    def test_only_accepted_products_and_no_portrait_reads(self):
        read = Path.read_bytes
        def product_only(path):
            self.assertEqual(path,self.front)
            return read(path)
        with patch.object(Path,"read_bytes",product_only):
            self.cli(0)
        sheet = self.out/"0001.png"
        self.assertEqual(list(self.out.iterdir()),[sheet])
        raw, composite, matte = np.split(cv.imdecode(np.frombuffer(sheet.read_bytes(),np.uint8),1),3)
        self.assertEqual(raw.shape[1],720)
        self.assertTrue((raw[0,0]==255).all())
        np.testing.assert_array_equal(composite[0,0],[132,141,157])
        self.assertEqual((matte.min(),matte.max()),(0,255))
        self.assertTrue((matte[:,:,0]==matte[:,:,2]).all())

    def test_never_overwrite_or_write_inside_data(self):
        self.out.mkdir()
        sentinel = self.out/"0001.png"
        sentinel.write_bytes(b"keep")
        self.cli(1)
        self.assertEqual(sentinel.read_bytes(),b"keep")
        self.out = self.data/"PID"/"review"
        self.cli(1)
        self.assertFalse(self.out.exists())

    def test_mismatched_replay_fails_before_writing(self):
        self.pairs.write_text(self.pairs.read_text().replace("90001","wrong",1))
        self.cli(1)
        self.assertFalse(self.out.exists())
