"""Two controlled still views from one reference. Only verified LivePortrait base modules are loaded."""
import importlib.util
import math
import sys

import cv2 as cv
import numpy as np
import torch


def _models(root):
    package = root / "modules" / "__init__.py"
    spec = importlib.util.spec_from_file_location("_portrait_layers", package)
    sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[spec.name])
    from _portrait_layers.appearance_feature_extractor import AppearanceFeatureExtractor
    from _portrait_layers.motion_extractor import MotionExtractor
    from _portrait_layers.spade_generator import SPADEDecoder
    from _portrait_layers.warping_network import WarpingNetwork

    common = dict(block_expansion=64, max_features=512, num_down_blocks=2)
    return {
        "appearance_feature_extractor": AppearanceFeatureExtractor(
            image_channel=3, reshape_channel=32, reshape_depth=16, num_resblocks=6, **common),
        "motion_extractor": MotionExtractor(num_kp=21, backbone="convnextv2_tiny"),
        "warping_module": WarpingNetwork(
            num_kp=21, reshape_channel=32, estimate_occlusion_map=True, **common,
            dense_motion_params=dict(block_expansion=32, max_features=1024,
                                     num_blocks=5, reshape_depth=16, compress=4)),
        "spade_generator": SPADEDecoder(upscale=2, **common)
    }


def rotation(pitch, yaw, roll):
    # The upstream network uses row vectors.
    x, y, z = (math.radians(t) for t in (pitch, yaw, roll))
    cx, cy, cz = map(math.cos, (x, y, z))
    sx, sy, sz = map(math.sin, (x, y, z))
    return [[cz*cy, sz*cy, -sy],
            [cz*sy*sx-sz*cx, sz*sy*sx+cz*cx, cy*sx],
            [cz*sy*cx+sz*sx, sz*sy*cx-cz*sx, cy*cx]]


class Studio:
    def __init__(self, root, *, cpu=False):
        torch.set_num_threads(4)
        self.device = "cuda" if not cpu and torch.cuda.is_available() else "cpu"
        self.hardware = torch.cuda.get_device_name() if self.device == "cuda" else "CPU"
        models = _models(root)
        for key, model in models.items():
            state = torch.load(root / (key + ".pth"), map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval().to(self.device)
        self.appearance, self.motion, self.warp, self.decode = models.values()

    @torch.inference_mode()
    def turns(self, image, preserve_front, *, turn_degrees=24., intermediate=False, profile_targets=None):
        targets = [0.] if intermediate else ([] if preserve_front else [0.]) + [-turn_degrees, turn_degrees]
        # Wider turns are an opt-in second pass. Keep normal synthesis,
        # weak-view recovery and re-centring on their original movement cap.
        span = 43 if turn_degrees > 31 and not intermediate else 31
        if profile_targets is not None:
            if not preserve_front or intermediate:
                raise ValueError("Invalid profile targets.")
            self._validate_profiles(profile_targets)
            targets = profile_targets
            span = 80
        images = self._render(self._encode(image), targets, span, intermediate)
        return [image, *images] if preserve_front else images

    @staticmethod
    def _validate_profiles(targets):
        if len(targets) not in (1,2) or any(abs(a) not in (55,57,60,65) for a in targets):
            raise ValueError("Invalid profile targets.")

    @torch.inference_mode()
    def prepare_profile(self, image, *, masks=None):
        """Share one motion estimate and feature volume across the two turns."""
        source = self._encode(image)
        if masks is not None:
            from .pose_input import pose_input, shoulder_weights
            repaired = pose_input(image, masks)
            if repaired is not image:
                size, motion, pose, features = source
                weights = shoulder_weights(image, repaired, features.shape[-2:], masks)
                tensor = self._tensor(repaired)
                with torch.autocast(device_type=self.device, enabled=self.device=="cuda", dtype=torch.float16):
                    patch = self.appearance(tensor)
                weight = features.new_tensor(weights)
                source = size, motion, pose, features + (patch - features) * weight

        @torch.inference_mode()
        def render(target, *, gaze=0.):
            batch = isinstance(target, (list, tuple))
            targets = target if batch else [target]
            self._validate_profiles(targets)
            if not 0 <= gaze <= .017:
                raise ValueError("Invalid profile gaze adjustment.")
            images = self._render(source, targets, 80, gaze=gaze)
            return images if batch else images[0]

        return render

    def _tensor(self, image):
        small = cv.resize(image, (256, 256), interpolation=cv.INTER_AREA)
        rgb = cv.cvtColor(small, cv.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device).float()/255

    def _encode(self, image):
        tensor = self._tensor(image)
        m = self.motion(tensor)
        angles = torch.cat([m[key] for key in ("pitch", "yaw", "roll")])
        pose = (angles.softmax(-1) @ torch.arange(66., device=self.device)*3-97.5).tolist()
        with torch.autocast(device_type=self.device, enabled=self.device=="cuda", dtype=torch.float16):
            features = self.appearance(tensor)
        return image.shape[0], m, pose, features

    def _render(self, source, targets, span, intermediate=False, *, gaze=0.):
        size, m, (pitch, yaw, roll), features = source
        mats = [rotation(pitch, yaw, roll)]
        if intermediate:
            pitch -= max(-10.,min(10.,pitch))
        for target in targets:
            bounded = max(yaw-span, min(yaw+span, target))
            mats.append(rotation(pitch, bounded, roll))
        kp = m["kp"].reshape(1, -1, 3)
        exp = m["exp"].reshape(1, -1, 3)
        if gaze:
            # In this 21-point motion model, the two eye controls move
            # horizontally together. Only change the driving poses. Keep
            # the original and any other candidates independent.
            exp = exp.expand(len(mats), -1, -1).clone()
            for index, target in enumerate(targets, 1):
                for eye in (11, 15):
                    exp[index, eye, 0] += math.copysign(gaze, target)
        poses = m["scale"].view(1,1,1) * (kp @ kp.new_tensor(mats) + exp)
        poses[:, :, :2] += m["t"][:, None, :2]
        with torch.autocast(device_type=self.device, enabled=self.device=="cuda", dtype=torch.float16):
            n = len(targets)
            warped = self.warp(features.expand(n,-1,-1,-1,-1), poses[1:], poses[:1].expand(n,-1,-1))
            rendered = self.decode(warped["out"]).float().clamp_(0,1)
        pixels = (rendered.permute(0,2,3,1)*255).round().byte().cpu().numpy()
        result = []
        for rgb in pixels:
            bgr = cv.resize(rgb[:,:,::-1],(size,size),interpolation=cv.INTER_CUBIC)
            result.append(bgr)
        return result
