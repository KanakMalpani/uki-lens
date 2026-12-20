"""Exercise one-side recovery without a camera, model, or GPU."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from tryon import deep
from tryon.face import Portrait
from tryon.profile_source import _crown_alpha, attach_alternate, clean_context


def photo(yaw, identity=.8, *, chin=420):
    points = np.zeros((478,3),np.float32)
    points[[10,152,2,13,14],1] = [100,chin,292,335,339]
    points[[33,133,263,362],1] = 222
    points[[468,473],:2] = [6,6]
    return Portrait(np.array([identity]),points,yaw,None)


class ProfileRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.front = photo(0)
        self.right, self.left = photo(-55), photo(54)
        self.turn = Mock()
        studio = SimpleNamespace(device="cuda",prepare_profile=Mock(return_value=self.turn))
        self.vision = SimpleNamespace(studio=studio,
            prepare=Mock(return_value=(self.front,self.front.points,np.ones(1),{},None)),
            portrait=lambda image,*a,**kw: image, feature=lambda image,points: image)
        self.engine = SimpleNamespace(economy=False,hourly=1.,recover_profiles=True,
            frames={"a":{}},vision=self.vision,product=lambda frame: ((None,)*4,None))
        self.lens = np.ones((13,13))
        self.rejections = []
        self.projected = []

        def inspect(vision,ref,q,out,measurement):
            self.projected.append(q)
            issues = ["Identity uncertain with this frame."] if q.angle in self.rejections else []
            return dict(normalized_width_px=140),issues

        self.enterContext(patch.multiple(deep,
            read_photo=lambda image:image, display_light=lambda image,*a:image,
            enhance_eyes=lambda image,*a:image, rim_source=lambda *a:None,
            side_layers=lambda *a:(None,None), fit=lambda *a:dict(scale=1.,width_mm=140),
            bridge_fit=lambda *a:None, refine_profile=lambda *a,**kw:None,
            _restore_expression=lambda *a:None, inspect=inspect,
            render=lambda q,*a,**kw:SimpleNamespace(image=q.image,lens=self.lens,temple_detail=None),
            encode=lambda image:float(image[0])))

    def preview(self,*retries,target=60):
        self.turn.side_effect = [[self.right,self.left],*retries]
        return deep.preview(self.engine,b"selfie","a",target,None,complete=True)

    def test_missing_frame_is_a_recoverable_error_without_private_paths(self):
        self.engine.product = Mock(side_effect=OSError("private-catalogue-path"))
        with self.assertRaises(deep.Reject) as error:
            self.preview()
        self.assertEqual(error.exception.code,"frame_unavailable")
        self.assertNotIn("private",str(error.exception))
        self.assertIsNone(error.exception.slot)

    def test_pending_product_forces_fresh_profile_without_closing_incident(self):
        memory = self.engine.product_memory = Mock()
        memory.route.return_value = dict(route="fresh", status="pending")
        self.engine.product = Mock(return_value=((None,)*4, False))
        self.assertTrue(self.preview()["complete"])
        memory.route.assert_called_once_with("a")
        self.engine.product.assert_called_once_with(self.engine.frames["a"], fresh=True)
        memory.finish.assert_not_called()

    def test_accepted_batch_is_unchanged(self):
        result = self.preview()
        self.assertTrue(result["complete"])
        self.turn.assert_called_once_with([60,-60])
        self.turn.alternate.assert_not_called()
        self.assertEqual([v["yaw"] for v in result["views"]],[-55,54])

    def test_reusing_a_shallow_photo_after_generation_failed_is_an_explicit_fallback(self):
        self.right.angle, self.left.angle = -30., 58.
        self.right.identity = self.left.identity = .8
        self.vision.prepare.side_effect = [
            (v,v.points,np.ones(1),{},None) for v in (self.front,self.right,self.left)]
        with patch.object(deep,"_profile_candidates",return_value=[]):
            result = deep.preview(self.engine,b"front","a",60,
                                  {"right":b"right","left":b"left"},complete=True)
        right, left = result["views"]
        self.assertEqual((right["source"],right["yaw"],right["fallback"]),("supplied",-30.,True))
        self.assertEqual((left["source"],left["yaw"],left["fallback"]),("supplied",58.,False))

    def test_matching_supplied_profiles_skip_generation_and_keep_source_labels(self):
        self.left.angle = 58.
        self.right.identity = self.left.identity = .8
        sides = {"right":b"right","left":b"left"}
        self.vision.prepare.side_effect = [
            (v,v.points,np.ones(1),{},None) for v in (self.front,self.right,self.left)]
        result = deep.preview(self.engine,b"front","a",60,sides,complete=True)
        self.assertTrue(result["complete"])
        self.assertEqual([(v["source"],v["yaw"]) for v in result["views"]],
                         [("supplied",-55.),("supplied",58.)])
        self.vision.studio.prepare_profile.assert_not_called()
        self.turn.assert_not_called()

    def test_alternate_encoding_is_lazy_and_shared_across_directions(self):
        image = np.full((64,64,3),128,np.uint8)
        studio = Mock()
        shared = SimpleNamespace()
        attach_alternate(studio,image,shared,[image,image])
        studio.prepare_profile.assert_not_called()
        render = studio.prepare_profile.return_value
        render.return_value = image.copy()
        for command in (65,-60):
            result = shared.alternate(command,scale=.91)
            np.testing.assert_array_equal(result,image)
        studio.prepare_profile.assert_called_once()
        self.assertEqual(render.call_args_list,[call(65,gaze=0.),call(-60,gaze=0.)])
        shared.alternate(57,gaze=.012,scale=1.23)
        self.assertEqual(studio.prepare_profile.call_count,2)
        render.assert_called_with(57,gaze=.012)

    def test_zoom_uses_same_side_context_for_the_shoulders(self):
        image = np.full((192,192,3),100,np.uint8)
        studio, shared = Mock(), SimpleNamespace()
        studio.prepare_profile.return_value.return_value = image
        attach_alternate(studio, image, shared, [image-50,image+50])
        for command, expected in [(60,50),(-60,150)]:
            result = shared.alternate(command, scale=1.23)
            self.assertTrue((result[:8]==expected).all())
            self.assertTrue((result[-8:]==expected).all())
            self.assertTrue((result[48:-48,48:-48]==100).all())
        self.assertEqual(studio.prepare_profile.call_count,1)
        for scale in (0, 2., float("nan")):
            with self.assertRaises(ValueError):
                shared.alternate(60,scale=scale)

    def test_detached_background_cleanup_keeps_the_face_and_nearby_hair(self):
        pixels = np.full((220,220,3),255,np.uint8)
        pixels[:,56:160]=100
        pixels[65:78,190:202]=84
        pixels[3:12,15:22]=60
        hair = np.zeros((220,220),np.float32)
        hair[3:12,15:22]=1.
        view = Portrait(pixels, np.zeros((478,3)), 55., .76, hair, np.zeros_like(hair))
        reader = Mock()
        reader.feature.return_value=np.array([.76])
        fixed=clean_context(reader,np.ones(1),view)
        self.assertTrue((fixed.image[65:78,190:202]==255).all())
        self.assertTrue((fixed.image[3:12,15:22]==60).all())
        np.testing.assert_array_equal(pixels[:,56:160], fixed.image[:,56:160])
        reader.feature.return_value=np.array([.44])
        self.assertIs(clean_context(reader,np.ones(1),view),view)

    def test_flat_photo_border_is_distinct_from_textured_hair(self):
        raw = np.zeros((320,320,3),np.uint8)
        raw[54:100,60:260] = (24,39,55)
        mask = np.zeros((320,256), np.float32)
        hair = mask.copy()
        hair[24:120,20:236] = 1.
        view = Portrait(raw[:,32:288].copy(),None,-52.,.72,hair,mask)
        alpha = _crown_alpha(raw,view)
        self.assertLess(alpha[25,128],.05)
        self.assertGreater(alpha[56,128],.99)
        self.assertTrue(np.all(alpha[-1]==1))
        self.assertIsNone(_crown_alpha(np.full_like(raw,200),view))
        self.assertIsNone(_crown_alpha(np.zeros_like(raw),view))

    def test_likeness_then_frame_failure_reuses_tighter_crop_without_gaze(self):
        self.right = photo(-53,.44)
        self.turn.alternate.side_effect = [photo(-51),photo(-49)]
        self.rejections = [-51]
        self.assertTrue(self.preview(photo(-49,.44))["complete"])
        self.assertEqual(self.turn.alternate.call_args_list,[
            call(60,gaze=0.,scale=1.23),call(57,gaze=0.,scale=1.23)])

    def test_likeness_failure_then_underturn_retries_only_missing_side(self):
        self.left = photo(52,.46)
        result = self.preview(photo(43),photo(48,.51))
        self.assertTrue(result["complete"])
        self.assertEqual(self.turn.call_args_list,[call([60,-60]),call(-55),call(-57)])
        self.turn.alternate.assert_not_called()
        self.vision.studio.prepare_profile.assert_called_once_with(self.front,masks=None)
        self.assertEqual([v["yaw"] for v in result["views"]],[-55,48])
        self.assertEqual([q.angle for q in self.projected],[0,-55,48])

    def test_failed_final_inspection_tries_a_shallower_pose(self):
        self.rejections = [-55]
        result = self.preview(photo(-50))
        self.assertTrue(result["complete"])
        self.assertEqual([q.angle for q in self.projected],[0,-55,-50,54])
        self.assertEqual(self.turn.call_args_list,[call([60,-60]),call(55)])

    def test_underturn_on_both_commands_uses_alternate_same_direction(self):
        self.left = photo(41)
        self.turn.alternate.side_effect = [photo(53,.47),photo(49)]
        result = self.preview(photo(46))
        self.assertTrue(result["complete"])
        self.assertEqual(self.turn.call_args_list,[call([60,-60]),call(-65)])
        self.assertEqual(self.turn.alternate.call_args_list,[
            call(-65,gaze=0.,scale=.91),call(-60,gaze=0.,scale=.91)])
        self.assertEqual([q.angle for q in self.projected],[0,-55,49])

    def test_alternate_crop_responds_to_shortfall_or_repeated_lost_identity(self):
        self.right = photo(-53,.44)
        self.turn.alternate.return_value = photo(-54)
        self.assertTrue(self.preview(photo(-45),photo(-46))["complete"])
        self.turn.alternate.assert_called_once_with(60,gaze=0.,scale=.86)
        self.turn.reset_mock()
        self.turn.alternate.side_effect = [photo(-52,.46),photo(-49)]
        self.assertTrue(self.preview(photo(-49,.44))["complete"])
        self.assertEqual(self.turn.alternate.call_args_list,[
            call(60,gaze=0.,scale=1.23),call(57,gaze=.012,scale=1.23)])
        self.assertEqual(self.turn.call_args_list,[call([60,-60]),call(55)])

    def test_retry_cannot_bypass_direction_shape_likeness_or_angle(self):
        self.left = photo(42)
        for q in (photo(-55),photo(50,chin=510),photo(48,.47),photo(46.99)):
            with self.subTest(yaw=q.angle):
                self.turn.reset_mock()
                self.turn.alternate.side_effect = [q,q]
                result = self.preview(photo(44))
                self.assertFalse(result["complete"])
                self.assertIsNone(result["views"][1]["image"])
                self.assertEqual(self.turn.alternate.call_count,2)
        self.assertTrue(all(q.angle in (0,-55) for q in self.projected))

    def test_missing_eye_coverage_rejects_both_retries(self):
        self.right = photo(-55,.47)
        self.rejections = [-50]
        self.turn.alternate.return_value = photo(-53)
        # Make the last candidate fail the near-pupil check after inspection.
        self.turn.alternate.return_value.points[473,:2] = [1,1]
        result = self.preview(photo(-44),photo(-50))
        self.assertFalse(result["complete"])
        self.assertEqual([q.angle for q in self.projected],[0,-50,-53,54])
        self.assertIsNone(result["views"][0]["image"])
        self.assertEqual(result["views"][1]["yaw"],54)

    def test_missing_flag_or_other_target_keeps_existing_rejection(self):
        self.rejections = [-55]
        del self.engine.recover_profiles
        self.assertFalse(self.preview()["complete"])
        self.engine.recover_profiles = True
        self.assertFalse(self.preview(target=65)["complete"])
        self.assertEqual(self.turn.call_args_list,[call([60,-60]),call([65,-65])])
        self.turn.alternate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
