"""Rigid frame-plane tilt on a foreshortened pair of lenses."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from tryon import deep
from tryon.face import H, W, Portrait
from tryon.profile_fit import _LIDS, hinge_rotation
from tryon.render import fit, rim_source


class ProfileTiltTests(unittest.TestCase):
    def fixture(self, sign):
        # 2:1 compression on a 60 degree turn. Both hinges and the saddle
        # come from the same frame, with a high endpiece above the pupil.
        self.lens = np.zeros((111,281),np.float32)
        self.lens[7:104,10:126] = self.lens[7:104,155:271] = 1.
        self.matrix = np.array([[.5,0.,70.],[0.,1.,0.],[0.,0.,1.]])
        self.center = np.array([140.,55.])
        self.saddle = np.array([140.,44.,1.])
        self.hinge = (140+sign*135,35)
        self.other = (140-sign*135,35)
        self.ear = np.array([140+sign*185.,80.])
        self.view = SimpleNamespace(angle=-sign*60,points=np.zeros((478,3),np.float32))
        pupil = np.array([140+sign*35,51.])
        self.view.points[468 if sign<0 else 473,:2] = pupil
        t = np.arange(16)*np.pi/8
        self.lids = _LIDS[int(sign>0)]
        self.view.points[self.lids,:2] = pupil+np.column_stack((10*np.cos(t),6*np.sin(t)))

    def fit(self):
        return hinge_rotation(self.view,self.center,np.eye(2),280,self.lens,
                              np.zeros_like(self.lens),self.matrix,self.matrix,
                              self.hinge,self.other,self.ear,.4)

    def test_steep_return_uses_rigid_frame_coordinates_in_both_directions(self):
        for sign in (-1,1):
            with self.subTest(sign=sign):
                self.fixture(sign)
                change = self.fit()
                self.assertIsNotNone(change)
                np.testing.assert_allclose(change @ self.saddle,self.saddle,atol=1e-6)
                # Undo yaw. Neither the hinge separation nor the lens aspect
                # ratio may change, even if the image slope exceeds 5.5°.
                physical = np.linalg.inv(self.matrix) @ change @ self.matrix
                linear = physical[:2,:2]
                np.testing.assert_allclose(linear.T @ linear,np.eye(2),atol=1e-6)
                self.assertAlmostEqual(np.linalg.det(linear),1.)
                self.assertLessEqual(abs(math.degrees(math.atan2(*linear[::-1,0]))),5.5001)
                near,far = (change @ self.matrix @ [*point,1.] for point in (self.hinge,self.other))
                arm = self.ear-near[:2]
                axis = (near-far)[:2]
                self.assertGreater(math.degrees(math.atan2(axis[1],sign*axis[0])),7.)
                self.assertGreater(arm @ axis/(np.linalg.norm(arm)*np.linalg.norm(axis)),
                                   math.cos(math.radians(12)))

    def test_missing_ear_or_obstructed_upper_lid_cannot_drive_tilt(self):
        for sign in (-1,1):
            self.fixture(sign)
            self.view.points[self.lids[0],1] = 8.
            self.assertIsNone(self.fit())
            self.fixture(sign)
            self.ear = None
            self.assertIsNone(self.fit())

    def test_triplet_shares_the_front_size_and_keeps_both_ear_contacts(self):
        # Start at the projection boundary of the three-photo workflow. The
        # supplied front sets the dimensions. Each generated profile has its
        # own landmarks and ear, and must pass the ordinary hardware checks.
        image = np.full((H,W,3),180,np.uint8)
        p = np.zeros((478,3),np.float32)
        p[[234,454],0] = [116,396]
        p[[10,152],1] = [100,500]
        p[[468,473],:2] = [[193,290],[319,290]]
        p[[469,471,474,476],0] = [181.3,204.7,307.3,330.7]
        p[[168,6],:2] = [[256,284],[256,298]]
        front = Portrait(image,p,0.,1.)
        frame = SimpleNamespace(width=140,temple_length_mm=145,band=None,label=None,label_kind=None)
        measure = fit(front,frame)
        self.fixture(1)
        alpha = np.zeros_like(self.lens)
        for x in (6,151):
            cv.rectangle(alpha,(x,4),(x+123,106),1,6)
        cv.rectangle(alpha,(128,32),(152,37),1,-1)
        asset = np.full((*alpha.shape,3),25,np.uint8),alpha,self.lens,None,False
        texture = rim_source(*asset[:2])
        reader = SimpleNamespace(feature=lambda *_: np.ones(1))
        def project(view, supplied=False):
            return deep._project(reader,np.ones(1),view,asset,measure,front,texture,
                                 None,None,supplied=supplied)

        self.assertEqual(project(front,True)["source"],"supplied")
        for sign in (-1,1):
            pts = p.copy()
            pts[[234,454],0] = [186,326]
            pts[454,2] = -sign*140*math.sqrt(3)
            pts[[168,6,468,473],0] -= 80*sign
            pts[[468,473],0] = [256-80*sign-46,256-80*sign+46]
            for pupil,lids in zip((468,473),_LIDS):
                t = np.arange(16)*np.pi/8
                pts[lids,:2] = pts[pupil,:2]+np.column_stack((10*np.cos(t),6*np.sin(t)))
            view = Portrait(image,pts,-sign*60.,1.,None,np.zeros((H,W),np.float32))
            ear = np.float32([256+sign*160,315])
            with (patch("tryon.render._ear_root",return_value=ear),
                  patch.object(deep,"inspect",wraps=deep.inspect) as check):
                self.assertEqual(project(view)["source"],"generated")
                self.assertEqual(project(view,True)["source"],"supplied")
                result = check.call_args.args[3]
            self.assertEqual(result.ear_contact,"ear")
            self.assertLessEqual(result.ear_gap_px,2.)
            self.assertGreater(result.hinge_overlap_px,0)
            self.assertAlmostEqual(result.width,140.,places=3)
