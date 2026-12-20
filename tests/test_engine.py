import unittest
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tryon.engine import Engine, price
from tryon.face import Portrait, Reject, read_photo
from tryon.studio import rotation
from tryon.verify import check_portraits, inspect, allow_selection


class EngineeringTests(unittest.TestCase):
    def test_cloud_units(self):
        self.assertAlmostEqual(price(1),4.77708361)
        self.assertLess(price(4.18),20)
        self.assertGreater(price(4.19),20)

    def test_bad_input_is_not_a_job(self):
        with self.assertRaises(Reject):
            read_photo(b"invalid")
        for ids in ([],["1","1"],["../1"],["9"],list(map(str,range(11)))):
            with self.assertRaises(Reject):
                allow_selection(ids,{"1":object()})

    def test_cache_detects_updated_file(self):
        engine = Engine.__new__(Engine)
        engine.assets = OrderedDict()
        with TemporaryDirectory() as folder, patch("tryon.engine.cutout",return_value=object()) as cut:
            file = Path(folder)/"front.jpg"
            file.write_bytes(b"first")
            frame = SimpleNamespace(front=file,temple=None,alternatives=(),pid="1")
            self.assertFalse(engine.product(frame)[1])
            self.assertTrue(engine.product(frame)[1])
            file.rename(Path(folder)/"before.jpg")
            file.write_bytes(b"second")
            import os
            os.utime(file,(100,100))
            self.assertFalse(engine.product(frame)[1])
            self.assertEqual(cut.call_count,2)

    def test_pose_and_identity_gates(self):
        pts = np.zeros((478,3),np.float32)
        pts[473,0] = 100
        def portrait(angle,sim=1.):
            return Portrait(None,pts,angle,sim)
        check_portraits([portrait(0),portrait(-22),portrait(20)])
        for last in [portrait(-21),portrait(7),portrait(20,.2),portrait(20,float("nan"))]:
            with self.assertRaises(Reject):
                check_portraits([portrait(0),portrait(-22),last])
        mat = np.array(rotation(0,24,0))
        np.testing.assert_allclose(mat @ np.array(rotation(0,-24,0)),np.eye(3),atol=1e-6)

    def test_detached_hinge_and_modified_face_are_blocked(self):
        pts = np.zeros((478,3),np.float32)
        pts[454,0] = 80
        view = Portrait(np.zeros((120,120,3),np.uint8),pts,24,.85)
        rim = np.zeros((120,120),np.float32)
        rim[50:54,20:100] = 1
        image = (rim[:,:,None]*np.full_like(view.image,64)).astype(np.uint8)
        result = SimpleNamespace(image=image,rim=rim,texture=image.copy(),support=rim>0,
            lens=np.ones_like(rim),arm_px=35,hinge_overlap_px=4,rim_connected=.99,tint=False,
            ear_contact="ear",ear_gap_px=1.)
        vision = SimpleNamespace(feature=lambda im,p:np.ones(1))
        def issues():
            return inspect(vision,np.ones(1),view,result,dict(ratio=1.))[1]
        self.assertFalse(issues())
        result.hinge_overlap_px=0
        self.assertTrue(issues())
        result.hinge_overlap_px=4
        result.ear_gap_px=6
        self.assertTrue(issues())
        result.ear_gap_px=1
        result.image[10,10]=255
        self.assertTrue(issues())
