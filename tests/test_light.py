"""Synthetic CPU regressions for display tones and clear lenses."""
import unittest

import numpy as np

from tryon.face import H, W, Portrait, adjust_exposure, display_light, studio_alignment
from tryon.render import render


class DisplayLightTests(unittest.TestCase):
    def test_close_landscape_crop_keeps_real_collar_pixels(self):
        eye = np.array([614.,440.])
        matrix, scale = studio_alignment(eye,-1.7,.60,960)
        self.assertTrue(.60 < scale <= .60*1.18)
        corners = np.array([[64,640,1],[576,640,1]])
        inv = np.linalg.inv(np.vstack([matrix,[0,0,1]]))
        self.assertLessEqual((corners@inv.T)[:,1].max(),959)
        self.assertAlmostEqual(np.linalg.norm(matrix[0,:2]),np.linalg.norm(matrix[1,:2]))
        self.assertEqual(studio_alignment(eye,0,.60,1350)[1],.60)

    def test_detector_gamma_is_reversed_for_skin_and_hair(self):
        for light in (99, 61):
            with self.subTest(light=light):
                # The two skin shades have equal coverage in the metering crop.
                source = np.full((H, W, 3), (14, 21, 28), np.uint8)
                skin = np.array([light - 23, light - 3, light + 15])
                source[200:410, 220:420] = skin - 14
                source[200:410, 320:420] = skin + 14
                normalized, info = adjust_exposure(source.copy())
                self.assertEqual(info["luminance"], light)
                self.assertLess(info["gamma"], 1)
                shown = display_light(normalized.copy(), info)
                for y, x in ((100, 300), (280, 250), (280, 370)):
                    original = source[y, x].astype(int)
                    error = abs(shown[y, x] - original)
                    if light == 99:
                        self.assertLessEqual(error.max(), 1)
                    else:
                        self.assertTrue(np.all(error < abs(normalized[y, x] - original)))

    def test_dim_to_normal_light_never_reverses_exposure_order(self):
        measured = []
        for level in range(20,111,5):
            # Keep contrast for the focus check and the centre at the measured mean.
            ramp = np.full((H,W,3),level,np.uint8)
            ramp[:,0::4] -= 12
            ramp[:,2::4] += 12
            normalized,info = adjust_exposure(ramp)
            shown = display_light(normalized,info)
            measured.append(int(shown[260,261,0]))
        self.assertEqual(measured,sorted(measured))
        self.assertLess(measured[0],60)
        self.assertGreater(measured[0],40)
        self.assertEqual(measured[-1],110)

    def test_black_and_white_endpoints(self):
        image = np.zeros((32, 64, 3), np.uint8)
        image[:, 32:] = 255
        for generated in (False, True):
            shown = display_light(image.copy(), dict(luminance=99, gamma=.78), generated)
            np.testing.assert_array_equal(shown, image)

    def test_generated_detail_is_bounded_and_neutral(self):
        image = np.full((32, 64, 3), 65, np.uint8)
        image[:, 32:] = 190
        shown = display_light(image.copy(), {}, generated=True)
        delta = shown.astype(int) - image
        self.assertLess(delta[16, 31, 0], 0)
        self.assertGreater(delta[16, 32, 0], 0)
        self.assertLessEqual(abs(delta).max(), 7)
        np.testing.assert_array_equal(shown[:, :, 0], shown[:, :, 1])
        np.testing.assert_array_equal(shown[:, :, 0], shown[:, :, 2])

    def test_clear_lens_preserves_eye_contrast(self):
        points = np.zeros((478, 3))
        points[[234, 454], :2] = [[120, 300], [392, 300]]
        points[[468, 473], :2] = [[198, 280], [314, 280]]
        image = np.full((H, W, 3), 203, np.uint8)
        for x in (198, 314):
            image[274:287, x-6:x+7] = (21, 31, 43)
        view = Portrait(image.copy(), points, 0, 1)
        # Clear material only, with no hardware to cast a shadow.
        lens = np.ones((100, 260), np.float32)
        product = np.full((*lens.shape, 3), 255, np.uint8)
        asset = (product, np.zeros_like(lens), lens, None, False)
        result = render(view, asset, dict(width_mm=130, scale=2), view)
        for x in (198, 314):
            eye = np.s_[280, x-16:x+17]
            self.assertTrue(np.all(result.lens[eye] > .99))
            np.testing.assert_array_equal(result.image[eye], image[eye])
