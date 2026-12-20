"""Verify catalogue replacement without models or catalogue data."""
from collections import OrderedDict
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tryon import temple
from tryon.catalog import Frame
from tryon.engine import Engine


def replace_photo(path):
    stamp = path.stat().st_mtime_ns
    path.write_bytes(b"after!")
    os.utime(path, ns=(stamp, stamp))


class CatalogueCacheTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        front, side, other, extra = [root / name for name in ("front", "side", "other", "extra")]
        for path in (front, side, other, extra):
            path.write_bytes(b"before")
        self.frame = Frame("1", front, side, None, None, (extra,))
        self.other = Frame("2", other, None, None, None)
        self.engine = Engine.__new__(Engine)
        self.engine.assets = OrderedDict()

    def test_all_sources_refresh_without_evicting_unrelated_product(self):
        product = self.engine.product
        with patch("tryon.engine.cutout", side_effect=lambda frame: object()) as extract:
            asset, _ = product(self.frame)
            other, _ = product(self.other)
            for path in (self.frame.front, self.frame.temple, *self.frame.alternatives):
                replace_photo(path)
                updated, cached = product(self.frame)
                self.assertFalse(cached)
                self.assertIsNot(asset, updated)
                asset = updated
                self.assertEqual(product(self.frame), (asset, True))
                self.assertEqual(product(self.other), (other, True))
            self.assertEqual(extract.call_count, 5)
            self.frame.front.unlink()
            with self.assertRaises(OSError):
                product(self.frame)

    def test_changed_during_extraction_does_not_poison_cache(self):
        with patch("tryon.engine.cutout", side_effect=lambda frame: replace_photo(frame.front)):
            with self.assertRaises(OSError):
                self.engine.product(self.frame)
        self.assertFalse(self.engine.assets)

    def test_panel_outer_and_accent_refresh_for_same_metadata(self):
        arm = np.zeros((10, 236, 3), np.uint8)
        with patch("tryon.temple.read_photo", side_effect=lambda raw: raw), \
                patch("tryon.temple.extract_panel", side_effect=lambda raw: raw), \
                patch("tryon.catalog.crop", return_value=arm) as crop, \
                patch("tryon.temple._outer_strip", side_effect=[(arm, 1), (arm, 2)]):
            for expected, detail in ((b"before", 1), (b"after!", 2)):
                for _ in range(2):
                    self.assertEqual(temple.panel_for(self.frame), expected)
                    self.assertEqual(temple.arm_source(self.frame)[1], detail)
                    self.assertIsNone(temple.accent_for(self.frame, arm))
                self.assertEqual(crop.call_count, 2 * detail)
                replace_photo(self.frame.temple)
