"""CPU-only regressions for tight landscape selfies and their two turns."""
import unittest

import cv2 as cv
import numpy as np

from tryon.face import H, W, display_light, source_bottom, studio_alignment


def aligned(image, matrix):
    square = cv.warpAffine(image, matrix, (H,H), flags=cv.INTER_CUBIC, borderValue=(255,)*3)
    return square[:, (H-W)//2:(H+W)//2]


class PaddingTests(unittest.TestCase):
    def test_tight_landscape_uses_real_hair_and_collar_pixels(self):
        eye = np.array([640.,454.])
        # The previous 18 px drop and 1.18x zoom left 34 white rows above
        # and 39 below. A textured collar reveals any replication or smearing.
        image = np.full((960,1280,3), 90, np.uint8)
        image[:, :, 0] = (np.arange(960)[:,None] % 64)*2 + 20
        image[:100,:,1] = 30
        image[-100:,:,2] = 35
        old = cv.getRotationMatrix2D(tuple(eye), 0, .50*1.18)
        old[:,2] += [H/2,H*.444+18]-eye
        self.assertTrue((aligned(image,old)[-37:] == 255).all())
        for roll in (-1.7,0,1.7):
            with self.subTest(roll=roll):
                matrix, zoom = studio_alignment(eye,roll,.50,len(image))
                out = aligned(image,matrix)
                self.assertEqual(out.shape,(640,512,3))
                self.assertIsNone(source_bottom(matrix,len(image)))
                self.assertTrue((out[0,:,1] == 30).all())
                self.assertTrue((out[-1,:,2] == 35).all())
                self.assertGreater(len(np.unique(out[-32:,W//2,0])),25)
                np.testing.assert_allclose(matrix[:,:2] @ matrix[:,:2].T, np.eye(2)*zoom**2, atol=1e-9)

    def test_original_alignment_unchanged_when_collar_already_fits(self):
        eye = np.array([614.,440.])
        for height in (960,1350):
            with self.subTest(height=height):
                roll, scale = -1.7,.60
                expected = cv.getRotationMatrix2D(tuple(eye),roll,scale)
                expected[:,2] += [H/2,H*.444]-eye
                inv = cv.invertAffineTransform(expected)
                bottom = max(inv[1]@[x,H,1] for x in (64,576))
                if bottom > height-2:
                    drop = min(18.,(bottom-height+2)*scale*.35)
                    scale *= (bottom-eye[1]-drop*inv[1,1])/(height-2-eye[1])
                    expected = cv.getRotationMatrix2D(tuple(eye),roll,scale)
                    expected[:,2] += [H/2,H*.444+drop]-eye
                matrix, actual_scale = studio_alignment(eye,roll,.60,height)
                np.testing.assert_array_equal(matrix,expected)
                self.assertEqual(actual_scale,scale)
                self.assertIsNone(source_bottom(matrix,height))

    def test_extreme_crop_masks_only_unsupported_rows_in_all_views(self):
        for roll, generated in ((0,False),(-3,True),(3,True)):
            with self.subTest(roll=roll,generated=generated):
                matrix, zoom = studio_alignment(np.array([640.,520.]),roll,.5,920)
                self.assertLessEqual(zoom,.50*1.38)
                edge = source_bottom(matrix,920)
                self.assertIsNotNone(edge)
                y,x = np.ogrid[:H,:W]
                a,b,c = cv.invertAffineTransform(matrix)[1]
                real = (a*(x+(H-W)//2)+b*y+c) <= 919
                # Simulate the clothing mask incorrectly darkening padded rows.
                portrait = np.full((H,W,3),70,np.uint8)
                portrait[~real] = 26
                portrait[-8::2] = 100
                untouched = portrait.copy()
                baseline = display_light(portrait,{},generated)
                shown = display_light(portrait,{"source_bottom_px":edge},generated)
                np.testing.assert_array_equal(shown[real],baseline[real])
                self.assertTrue((shown[~real] == 255).all())
                np.testing.assert_array_equal(portrait,untouched)
