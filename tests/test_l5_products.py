"""Catalogue edge cases exercised without customer or catalogue images."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from tryon.catalog import Frame, catalog, crop, cutout, product_front
from tryon.face import Reject


class ProductPhotoTests(unittest.TestCase):
    def test_exploded_ad_requires_a_symmetric_alternative_of_same_sku(self):
        with tempfile.TemporaryDirectory() as folder:
            sku = Path(folder)/"PID"/"123"
            sku.mkdir(parents=True)
            ad = np.full((300,720,3),255,np.uint8)
            cv.circle(ad,(120,140),110,(50,50,50),-1)
            cv.line(ad,(100,40),(690,240),(20,20,20),5)
            self.assertTrue(cv.imwrite(str(sku/"ads_product_src__front.png"),ad))
            with self.assertRaises(Reject):
                product_front(catalog(folder)[1]["123"])

            base = np.full_like(ad,255)
            for x in (180,539):
                cv.ellipse(base,(x,140),(150,110),0,0,360,(75,75,75),4)
            cv.line(base,(330,140),(389,140),(75,75,75),4)
            alternate = sku/"ads_product_src__b.png"
            self.assertTrue(cv.imwrite(str(alternate),base))
            np.testing.assert_array_equal(product_front(catalog(folder)[1]["123"]),crop(alternate))

    def test_coloured_acetate_above_dark_neutral_floor(self):
        photo = np.full((240,720,3),255,np.uint8)
        for x in (180,539):
            cv.ellipse(photo,(x,112),(150,103),0,0,360,(185,195,220),18)
            cv.line(photo,(x-100,232),(x+100,232),(175,175,175),6)
        cv.line(photo,(330,80),(389,80),(185,195,220),15)
        with patch("tryon.catalog.product_front",return_value=photo):
            _,alpha,_,_,_ = cutout(Frame("1",None,None,None,None))
        self.assertLess(alpha[229:].max(),.05)
        self.assertGreater(alpha[220,180],.95)

    def test_pale_lens_below_folded_temple_tip(self):
        photo = np.full((200,720,3),255,np.uint8)
        for x in (180,539):
            cv.ellipse(photo,(x,97),(150,97),0,0,360,(205,205,205),1)
            cv.line(photo,(x-20,170),(x+20,170),(175,175,175),3)
            cv.line(photo,(x-20,194),(x+20,194),(170,170,170),1)
            cv.line(photo,(x-85,199),(x+85,199),(213,213,213),1)
        cv.line(photo,(330,97),(389,97),(115,115,115),3)
        with patch("tryon.catalog.product_front",return_value=photo):
            _,alpha,_,_,_ = cutout(Frame("1",None,None,None,None))
        for x in (180,539):
            self.assertGreater(alpha[194,x],.95)
            self.assertLess(alpha[199,x],.05)
