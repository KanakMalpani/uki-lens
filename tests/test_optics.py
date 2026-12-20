"""CPU-only optical regressions with synthetic landmarks and product photos."""
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from tryon.catalog import Frame, cutout
from tryon.face import H, W, Portrait
from tryon.render import render, _ear_root, _seat, rim_source


class OpticsTests(unittest.TestCase):
    def test_white_backdrop_cannot_leak_into_reduced_dark_rim(self):
        alpha = np.zeros((36,140),np.float32)
        alpha[10:20,10:130] = 1.
        alpha[20,10:130] = .35
        photo = np.full((*alpha.shape,3),255,np.uint8)
        photo[10:20,10:130] = (20,30,45)
        photo[20,10:130] = (216,221,228)
        photo[13:17,25:30] = 210  # specular highlight on the hardware
        filtered = rim_source(photo,alpha)
        down = cv.resize(filtered,(53,13),interpolation=cv.INTER_AREA)
        visible = down[:,20:40,3]>.01
        colours = down[:,20:40,:3][visible]/down[:,20:40,3][visible,None]
        np.testing.assert_allclose(colours,np.broadcast_to([20,30,45],colours.shape),atol=.01)
        self.assertGreater(filtered[15,27,0],200)
        self.assertFalse(filtered[-1].any())

    def test_nasal_root_limits_frame_motion_when_only_gaze_moves(self):
        p = np.zeros((478,3))
        p[[168,6],:2] = [[256,277],[256,296]]
        p[[33,133,362,263],:2] = [[170,288],[224,288],[288,288],[342,288]]
        for gaze in (-10,10):
            p[[468,473],:2] = [[198+gaze,284],[314+gaze,284]]
            x,y = _seat(p,np.eye(2),0,260,100)
            self.assertLess(abs(x-256),3)
            self.assertLess(abs(y-295),1)

    def test_gradient_photo_ignores_border_and_preserves_dark_product(self):
        photo = np.full((500,500,3),209,np.uint8)
        photo[:75] = 20
        photo[-75:] = 20
        for x in (135,365):
            cv.ellipse(photo,(x,245),(100,77),0,0,360,(22,22,22),12)
        cv.line(photo,(226,219),(274,219),(20,20,20),12)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"front.jpg"
            self.assertTrue(cv.imwrite(str(path),photo))
            product,alpha,lens,_,tint = cutout(Frame("3",path,None,None,None))
            self.assertFalse(tint)
            self.assertLess(product.shape[0],320)
            self.assertGreater(alpha[:,360].max(),.9)
            self.assertGreater(lens[:,180].max(),.9)

    def test_ear_boundary_and_foreground_hair(self):
        p = np.zeros((478,3))
        p[[234,454],:2] = [[120,300],[392,300]]
        p[[127,356],:2] = [[120,285],[392,285]]
        alpha = np.zeros((240,720),np.float32)
        cv.rectangle(alpha,(19,5),(700,234),1,8)
        asset = (np.zeros((*alpha.shape,3),np.uint8),alpha,np.zeros_like(alpha),None,False)
        for side in (-1,1):
            p[[468,473],:2] = [[198-40*side,260],[314-40*side,260]]
            skin = np.zeros((H,W),np.float32)
            x = 256+side*164
            cv.ellipse(skin,(x,302),(13,34),0,0,360,1,-1)
            view = Portrait(np.full((H,W,3),180,np.uint8),p,-side*24,1,1-skin,skin)
            target = _ear_root(view,np.eye(2),side)
            self.assertIsNotNone(target)
            self.assertLess(abs(target[0]-x),14)
            for mode in ("ear","hair","estimated"):
                result = render(view,asset,dict(width_mm=140,scale=1.85),view)
                self.assertEqual(result.ear_contact,mode)
                self.assertGreater(result.hinge_overlap_px,0)
                if mode=="ear":
                    self.assertLessEqual(result.ear_gap_px,2)
                    self.assertGreater(result.image[274,x].min(),135)
                    self.assertGreater(result.image[274,x+side*15].min(),160)
                    skin.fill(0)
                elif mode=="hair":
                    self.assertFalse(result.support[:,x].any())
                    view.hair.fill(0)
                else:
                    self.assertIsNone(result.ear_gap_px)

    def test_pale_bridge_and_intentionally_open_lower_rims(self):
        image = np.full((300,760,3),255,np.uint8)
        for x in (203,557):
            cv.ellipse(image,(x,150),(160,119),0,125,415,(190,200,210),9)
        cv.line(image,(351,110),(409,110),(241,245,245),8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"open.png"
            self.assertTrue(cv.imwrite(str(path),image))
            _,alpha,_,_,_ = cutout(Frame("2",path,None,None,None))
        self.assertGreater(alpha[:,360].max(),.35)
        self.assertFalse(alpha[-20:,155:185].any())

    def test_gradient_and_folded_temple(self):
        image = np.full((300,760,3),255,np.uint8)
        for x in (203,557):
            mask = np.zeros(image.shape[:2],np.uint8)
            cv.ellipse(mask,(x,150),(160,119),0,0,360,1,-1)
            y,col = np.where(mask)
            image[y,col] = (60+y[:,None]//2)
            cv.ellipse(image,(x,150),(160,119),0,0,360,(40,40,40),5)
        cv.line(image,(355,130),(405,130),(20,20,20),7)
        cv.line(image,(45,126),(153,212),(10,10,10),12)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"front.png"
            self.assertTrue(cv.imwrite(str(path),image))
            product,alpha,lens,_,tinted = cutout(Frame("1",path,None,None,None))
        self.assertTrue(tinted)
        self.assertGreater(int(product[180,116,0])-int(product[60,116,0]),40)
        self.assertGreater(lens[180,116],.95)
        self.assertLess(alpha[180,116],.05)
        self.assertGreater(alpha[-7:,145:185].max(),.95)

    def test_overlap_both_sides_and_no_wrap(self):
        p = np.zeros((478,3))
        p[[234,454],0] = [120,392]
        p[[127,356],:2] = [[98,265],[412,265]]
        alpha = np.zeros((240,720),np.float32)
        cv.rectangle(alpha,(19,5),(700,234),1,8)
        cv.line(alpha,(12,21),(706,21),1,9)
        asset = (np.full((*alpha.shape,3),50,np.uint8),alpha,np.zeros_like(alpha),None,False)
        for sign in (-1,1):
            view = Portrait(np.full((H,W,3),155,np.uint8),p,sign*28,1)
            p[[468,473],:2] = [[198+40*sign,260],[314+40*sign,270]]
            result = render(view,asset,dict(width_mm=140,scale=1.85),view)
            self.assertGreater(result.hinge_overlap_px,0)
            self.assertGreater(result.rim_connected,.99)
            p[[468,473],0] -= sign*170
            result = render(view,asset,dict(width_mm=140,scale=1.85),view)
            self.assertTrue(result.rim[:,0 if sign>0 else -1].any())
            self.assertFalse(result.support[:,-1 if sign>0 else 0].any())
