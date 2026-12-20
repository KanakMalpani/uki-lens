"""One-person input gate, studio crop, neural turns and identity features."""
import io
import math
from copy import copy
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass

import cv2 as cv
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps
from .studio import Studio
from .subject import isolate_foreground
from .restore import FrameCleaner, frame_mask

W, H = 512, 640


class Reject(ValueError):
    """Safe to show to a shopper."""
    def __init__(self, message="Choose another photo.", code="invalid_photo", slot="front"):
        super().__init__(message)
        self.code = code
        self.slot = slot


def check_distance(side, short_edge):
    if side < 96 or side < .11*short_edge or (side < 155 and side < .16*short_edge):
        raise Reject("Move closer so your face fills more of the picture. Keep both ears in view.", "too_far")


def adjust_exposure(base):
    """Measure the aligned face, so a bright window cannot hide a dark face."""
    gray = cv.cvtColor(base[200:410,220:420], cv.COLOR_BGR2GRAY)
    light = float(gray.mean())
    if light < 19 or (light < 65 and gray.std() < 6):
        raise Reject("It’s too dark to see your features. Face a soft light and retake.", "too_dark")
    if light > 244 or np.mean(gray>=252)>.47:
        raise Reject("Your face is washed out. Move out of direct light and retake.", "glare")
    if gray.std() < 7:
        raise Reject("Use even lighting on your face and hold still.", "low_contrast")
    gamma = 1.
    if light < 109:
        gamma = max(.43,math.log(122/255)/math.log(light/255))
    elif light > 192:
        gamma = min(1.6,math.log(180/255)/math.log(light/255))
    if gamma != 1.:
        base = cv.LUT(base, ((np.arange(256)/255)**gamma*255).astype(np.uint8))
    check = cv.cvtColor(base[234:354,225:415],cv.COLOR_BGR2GRAY)
    sharpness = float(cv.Laplacian(cv.resize(check,(128,80),interpolation=cv.INTER_AREA),cv.CV_32F).var())
    if sharpness < 5:
        raise Reject("Hold the camera steady and tap your face to focus.", "blur")
    return base,dict(luminance=round(light,1),gamma=round(gamma,3),sharpness=round(sharpness,1))


def read_photo(blob):
    if not 0 < len(blob) <= 15_000_000:
        raise Reject("Choose a photo under 15 MB.")
    try:
        with Image.open(io.BytesIO(blob), formats=["PNG", "JPEG", "WEBP"]) as src:
            if src.width * src.height > 24_000_000 or min(src.size) < 128:
                raise Reject("Use a larger crop or reduce the image to 24 megapixels.")
            src.thumbnail((2048, 2048))
            image = ImageOps.exif_transpose(src)
            if image.mode != "RGB":
                image = image.convert("RGB")
            return cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise Reject("Choose a valid JPG, PNG or WebP photo.") from exc


def display_light(image, info, generated=False):
    """Keep the detector's exposure normalization out of well-lit portraits."""
    gamma = info.get("gamma", 1.)
    light = info.get("luminance", 128.)
    if gamma < 1:
        # Keep the target increasing with exposure. Blending the normalized
        # image directly could make a dimmer photo look brighter than a
        # well-lit one. Only lift a fraction of a deep shadow's shortfall.
        target = light + .62*max(0.,76.-light)
        exponent = math.log(target/255)/math.log(light/255) if 0 < light < 76 else 1.
        values = np.arange(256,dtype=np.float32)
        lut = np.rint(255*np.minimum((values+.5)/255,1)**(exponent/gamma)).astype(np.uint8)
        lut[0],lut[-1] = 0,255
        image = cv.LUT(image,lut)
    if generated:
        # Restore local contrast lost when enlarging the 256px neural turns.
        # Keep the correction bounded, especially on the white silhouette.
        soft = cv.GaussianBlur(image,(0,0),1.65)
        detail = cv.addWeighted(image,1,soft,-1,128)
        lut = np.rint(.65*np.clip(np.arange(256)-128,-10,10)).astype(np.int16)
        image = cv.add(image,cv.LUT(detail,lut),dtype=cv.CV_8U)
    if "source_bottom_px" in info:
        # A very short input can end even inside the tightest safe crop.
        # Neither clothing segmentation nor a neural turn owns these pixels.
        edge = np.linspace(*info["source_bottom_px"], W)
        image = image.copy()
        image[np.arange(H)[:,None] > edge] = 255
    return image


def distance(p, a, b):
    return float(np.linalg.norm(p[a, :2] - p[b, :2]))


def studio_alignment(eye, roll, scale, height):
    """Frame a short landscape input without stretching the wearer's neck."""
    def align(zoom, drop):
        m = cv.getRotationMatrix2D(tuple(map(float, eye)), roll, zoom)
        m[:,2] += np.array([H/2, H*.444+drop])-eye
        return m

    matrix = align(scale, 0)
    inverse = cv.invertAffineTransform(matrix)
    bottom = max(inverse[1]@[x,H,1] for x in ((H-W)/2,(H+W)/2))
    if bottom > height-2:
        # Move the eye line slightly down, then zoom uniformly about it.
        # Limit both to keep hair, chin and temples within the crop.
        drop = min(18., (bottom-height+2)*scale*.35)
        margin = height-2-eye[1]
        needed = (bottom-eye[1]-drop*inverse[1,1])/max(margin,1)
        original = scale
        scale *= float(np.clip(needed,1.,1.18))
        if needed > 1.18 and inverse[1,1] > 0:
            # A tight landscape capture may leave white bands at BOTH ends.
            # Fit the rotated 512x640 window to the available source rows.
            # Move the eyes no lower than centre, and leave cubic filter support.
            sine, cosine = abs(inverse[1,0])*original, inverse[1,1]*original
            tilt = W/2*sine
            cover = (H*cosine + 2*tilt)/(height-4)
            collar = (H/2*cosine + tilt)/max(margin,1)
            scale = min(1.38*original, max(scale,cover,collar))
            min_eye_y = H - (margin*scale-tilt)/cosine
            max_eye_y = ((eye[1]-2)*scale-tilt)/cosine
            target = max(min_eye_y,min(H*.444+drop,max_eye_y))
            drop = float(np.clip(target,H*.43,H/2)) - H*.444
        matrix = align(scale, drop)
    return matrix, scale


def source_bottom(matrix, height):
    """Last source row in the displayed crop, at the left and right edges."""
    a,b,c = cv.invertAffineTransform(matrix)[1]
    if b <= 0:
        return None
    edge = [(height-1-c-a*x)/b for x in ((H-W)//2,(H+W)//2-1)]
    return list(map(float,edge)) if min(edge) < H-1 else None


def refine_shoulders(alpha, bg, cloth, hair, skin):
    """Suppress background caught above a shoulder in the aligned studio crop."""
    lower = slice(3*H//4, H)
    alpha, bg = alpha[lower], bg[lower]
    protected = hair[lower] + skin[lower]
    # A chair can look like clothing but produces a much wider uncertain
    # transition than a normal silhouette. Require background above the patch
    # and solid foreground below it before tightening the matte.
    weak = (bg > .13) & (bg < .80) & (cloth[lower] > .08) & (protected < .2)
    patches = cv.erode(weak.astype(np.uint8), np.ones((9,9), np.uint8),
                       borderType=cv.BORDER_CONSTANT, borderValue=0)
    if not cv.countNonZero(patches):
        return
    column = np.ones((81,1), np.uint8)
    patches &= cv.dilate((bg > .84).astype(np.uint8), column, anchor=(0,80))
    patches &= cv.dilate((bg < .08).astype(np.uint8), column, anchor=(0,0))
    if not cv.countNonZero(patches):
        return
    # Restrict the more expensive filtering to the affected columns, with
    # padding for the 23px dilation and Gaussian feather.
    x, _, width, _ = cv.boundingRect(patches)
    roi = slice(max(0,x-40), x+width+40)
    alpha, bg = alpha[:,roi], bg[:,roi]
    patches, protected = patches[:,roi], protected[:,roi]
    # Remove small isolated peaks in confidence, then feather only the
    # matte. Preserve hair, skin and the original texture of the garment.
    cap = np.clip((.19-bg)/.12, 0, 1)
    cap = cv.morphologyEx(cap, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
    cap = cv.GaussianBlur(cap, (0,0), 2)
    zone = cv.dilate(patches, np.ones((47,47), np.uint8))
    weight = cv.GaussianBlur(zone.astype(np.float32), (0,0), 4)
    weight *= np.clip((.25-protected)/.1, 0, 1)
    weight *= np.clip((bg-.04)/.05, 0, 1)
    alpha -= weight * np.maximum(alpha-cap, 0)


def complete_shirt_edges(alpha, cloth, dark, hair, skin):
    """Continue a cropped black shirt under the existing portrait matte."""
    # A narrow phone photo can end partway down either shoulder. Work from
    # each outer border inward and require a nearly vertical cut to the floor.
    for step in (1, -1):
        roi = np.s_[-200:, ::step]
        a, c, tone = alpha[roi], cloth[roi], dark[roi]
        if a[-32:, :5].mean() > .2:
            continue
        foreground = a[:, :180] > .5
        edge = foreground.argmax(axis=1)
        edge[~foreground.any(axis=1)] = 180
        x = int(np.median(edge[-48:]))
        if not 6 <= x <= 156 or np.max(np.abs(edge[-48:]-x)) > 10:
            continue
        # Stop at the first break in support, including a beard or hair.
        inside = np.s_[:, x+8:x+24]
        solid = (a[inside] > .95) & (c[inside] > .85)
        supported = (np.abs(edge-x) <= 14) & (solid.sum(axis=1) >= 8)
        start = int(np.flatnonzero(np.r_[True, ~supported])[-1])
        if len(edge)-start < 48 or start < 4:
            continue
        # Fit a shallow slope at the seam, rounding towards the sleeve.
        # Sample only solid cloth, never the white padding or a person's skin.
        seam = int(np.median(edge[start:start+12]))
        y, col = np.ogrid[start-4:len(edge), :x+22]
        d = np.maximum(seam-col, 0).astype(np.float32)
        top = start-3 + .38*d + .003*d*d
        fill = np.clip((y.astype(np.float32)-top+4)/8, 0, 1)
        patch = np.s_[start-4:, :x+22]
        protected = hair[roi][patch] + skin[roi][patch]
        # At a sharp cut the segmenter reports a thin, spurious skin line.
        # Retain confident pixels and even weak hair/skin with local support.
        support = cv.erode(protected, np.ones((7,7), np.uint8))
        fill *= np.clip((.20-support)/.07, 0, 1)
        fill[protected >= .36] = 0
        fill[col > edge[start-4:, None]+8] = 0
        sample = tone[inside][start:][solid[start:]]
        shade = np.median(sample) * (1-.12*np.minimum(d/110, 1))
        # Blend into the antialiased cut and leave solid foreground intact.
        weight = fill * np.clip((.99-a[patch]*c[patch])/.16, 0, 1)
        tone[patch] += weight*(shade-tone[patch])
        np.maximum(c[patch], fill, out=c[patch])
        np.maximum(a[patch], fill, out=a[patch])


def refine_collar(cloth, gray, body, hair, face):
    """Recover a bright fabric fold misclassified as a second patch of neck."""
    # Only inspect the lower quarter. Require two broad regions reaching the
    # bottom edge with a confident strip of clothing between them.
    lower = slice(3*H//4, H)
    body, cloth = body[lower], cloth[lower]
    runs = np.flatnonzero(np.diff(body[-1] > .3, prepend=False, append=False)).reshape(-1, 2)
    runs = runs[runs[:,1] - runs[:,0] >= 40]
    if len(runs) != 2:
        return
    gap = cloth[-12:, runs[0,1]:runs[1,0]]
    if gap.shape[1] < 12 or np.mean(gap) < .7:
        return

    # The main neck must continue up towards the jaw. Never recolour skin
    # connected to it, even when clothing overlaps the bottom of the neck.
    _, labels = cv.connectedComponents((body > .3).astype(np.uint8))
    neck, patch = labels[-1, runs.mean(axis=1).astype(int)]
    if neck == patch:
        return
    if np.any(labels[0] == patch):
        neck, patch = patch, neck
    if not np.any(labels[0] == neck) or np.any(labels[:40] == patch):
        return

    # Avoid treating an exposed shoulder like fabric. Require both brighter
    # material and more local texture than the wearer's own neck.
    gray = gray[lower]
    detail = cv.absdiff(gray, cv.GaussianBlur(gray, (0,0), 2.5))
    def sample(label):
        core = ((labels == label) & (body > .75)).astype(np.uint8)
        return cv.countNonZero(core), cv.mean(gray, core)[0], cv.mean(detail, core)[0]
    n, light, texture = sample(neck)
    p, bright, folds = sample(patch)
    if min(n,p) < 800 or bright < light+30 or folds < max(3., 2*texture):
        return
    # Extend across the ambiguous seam. Keep the original silhouette and
    # all hair, face and skin occlusion masks untouched.
    region = cv.dilate((labels == patch).astype(np.uint8), np.ones((15,15), np.uint8))
    support = np.clip((body+cloth-.08)/.36, 0, 1)
    dye = cv.GaussianBlur(region * support, (0,0), 2.)
    # Leave room for the final display sharpening kernel near the jaw.
    protected = cv.dilate(hair[lower] + face[lower], np.ones((15,15), np.uint8))
    dye *= np.clip((.35-protected)/.18, 0, 1)
    dye[(labels == neck) | (support == 0)] = 0
    np.maximum(cloth, dye, out=cloth)


def yaw(p):
    # z is in the same units as x. Positive yaw points to the viewer's right.
    return math.degrees(math.atan2(p[454, 2] - p[234, 2], distance(p, 234, 454)))


@dataclass
class Portrait:
    image: np.ndarray
    points: np.ndarray
    angle: float
    identity: float | None
    hair: np.ndarray | None = None
    skin: np.ndarray | None = None


@dataclass
class FrontAnalysis:
    """Bound to one aligned image in one request. Never sent to the client."""
    source: np.ndarray
    masks: list
    turns: list | None = None


class FeatureReader:
    """An independent recognizer for each concurrent verification step."""
    def __init__(self, path):
        self.recognizer = cv.FaceRecognizerSF.create(str(path), "")

    def feature(self, im, p):
        face = np.r_[np.zeros(4), p[[468, 473, 1, 61, 291], :2].flatten(), 1].astype(np.float32)
        return self._embedding(self.recognizer.alignCrop(im, face))

    def _embedding(self, aligned):
        feat = self.recognizer.feature(aligned).flatten().copy()
        return feat / max(np.linalg.norm(feat), 1e-8)


def map_views(vision,workers,fn):
    """Return results in front/right/left order. Never share a live recognizer."""
    if workers is None:
        return [fn(i,vision) for i in range(3)]
    readers = vision.readers()
    jobs = [workers.submit(fn,i,readers[i]) for i in (1,2)]
    try:
        return [fn(0,readers[0]), *(job.result() for job in jobs)]
    finally:
        wait(jobs)


class _PortraitReader(FeatureReader):
    def landmarks(self, im):
        found = self.mesh.process(cv.cvtColor(im, cv.COLOR_BGR2RGB)).multi_face_landmarks
        if found and len(found)>1:
            raise Reject("Several faces found. Keep just one person in view.", "multiple_faces")
        if not found:
            raise Reject("Use one clear, well-lit face with both eyes visible.")
        h, w = im.shape[:2]
        return np.array([(pt.x*w, pt.y*h, pt.z*w) for pt in found[0].landmark], np.float32)

    def portrait(self, im, ref, *, front_masks=None):
        return self._measure_portrait(self.finish(im,front_masks=front_masks),ref)

    def _measure_portrait(self, finished, ref):
        img, hair, skin = finished
        pts = self.landmarks(img)
        score = None if ref is None else float(ref @ self.feature(img,pts))
        return Portrait(img, pts, yaw(pts), score, hair, skin)


class _ProfileReader(_PortraitReader):
    """One side of one preview. Only the underlying models outlive the request."""
    def __init__(self, vision, mesh, segment, recognizer):
        self._vision = vision
        self.mesh = mesh
        self.segment = segment
        self.recognizer = recognizer
        self._meshes = {}
        self._features = {}

    def finish(self, im, *, front_masks=None):
        return self._vision.finish(im, front_masks=front_masks, segmenter=self.segment)

    def landmarks(self, im):
        # The same lit portrait is measured for expression and refinement.
        # Arrays can change in-place, and callers can edit returned points.
        key = (im.shape, im.dtype, im.tobytes())
        if key not in self._meshes:
            points = super().landmarks(im)
            if len(self._meshes) >= 4:
                del self._meshes[next(iter(self._meshes))]
            self._meshes[key] = points
        return self._meshes[key].copy()

    def _embedding(self, aligned):
        # Always redo alignment. Reuse SFace only for identical model input,
        # including when refinement rechecks the original against a candidate.
        key = (aligned.shape, aligned.dtype, aligned.tobytes())
        if key not in self._features:
            self._features[key] = super()._embedding(aligned)
        return self._features[key].copy()


class Vision(_PortraitReader):
    def __init__(self, root, *, cpu=False):
        cv.setNumThreads(2)
        self.studio = Studio(root,cpu=True) if cpu else Studio(root)
        self.cleaner = FrameCleaner(root.parent/"lama.pt",self.studio.device)
        self._recognition_path = root.parent/"sface.onnx"
        super().__init__(self._recognition_path)
        self._readers = []
        self.detector = self._new_detector()
        self._side_detector = None
        self.mesh = self._new_mesh()
        self._side_mesh = None
        self._segment_path = root.parent/"studio.tflite"
        self.segment = self._new_segmenter()
        self._side_segment = None

    def _new_segmenter(self):
        options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=self._segment_path.read_bytes()),
            output_confidence_masks=True)
        return mp.tasks.vision.ImageSegmenter.create_from_options(options)

    @staticmethod
    def _new_detector():
        return mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=.48)

    @staticmethod
    def _new_mesh():
        return mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=2,
                                               refine_landmarks=True, min_detection_confidence=.48)

    def profile_readers(self):
        """Lease separate CPU models under the engine lock until both sides join."""
        if self._side_mesh is None:
            self._side_mesh = self._new_mesh()
        if self._side_segment is None:
            self._side_segment = self._new_segmenter()
        return (_ProfileReader(self, self.mesh, self.segment, self.recognizer),
                _ProfileReader(self, self._side_mesh, self._side_segment, self.readers(2)[1].recognizer))

    def side_camera(self):
        """Lease the idle profile models to validate a second uploaded side.

        Use only for turned inputs with synthesis and cleaning disabled.
        The engine lock covers this lease, including the join on rejection.
        """
        if self._side_detector is None:
            self._side_detector = self._new_detector()
        side = self.profile_readers()[1]
        camera = copy(self)
        camera.detector = self._side_detector
        camera.mesh, camera.segment, camera.recognizer = side.mesh, side.segment, side.recognizer
        return camera

    def readers(self, count=3):
        # Profile previews only need one extra recognizer. Allocate the third
        # on demand for the standard three-way verification pool.
        while len(self._readers) < count-1:
            self._readers.append(FeatureReader(self._recognition_path))
        return (self, *self._readers[:count-1])

    def _locate(self, im, candidates):
        h,w = im.shape[:2]
        box = candidates[0].location_data.relative_bounding_box
        side = max(box.width*w, box.height*h)
        check_distance(side,min(h,w))
        x = int((box.xmin+box.width/2)*w)
        y = int((box.ymin+box.height/2)*h)
        r = int(side*1.12)
        left, top = max(0, x-r), max(0, y-r)
        crop = im[top:y+r,left:x+r]
        try:
            p = self.landmarks(crop)
        except Reject as exc:
            # In low light a face can be detected before the eye mesh is
            # reliable. Retry only the crop with brighter midtones, keeping
            # the unmodified input for the subsequent exposure check.
            if exc.code == "multiple_faces" or cv.mean(crop)[1] > 110:
                raise
            corrected = cv.LUT(crop,((np.arange(256)/255)**.52*255).astype(np.uint8))
            p = self.landmarks(corrected)
        p[:, :2] += [left, top]
        return p,side

    def _segment_input(self, base):
        rgb = cv.cvtColor(base,cv.COLOR_BGR2RGB)
        analysis = self.segment.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not analysis.confidence_masks or len(analysis.confidence_masks)<6:
            raise Reject("Could not check your eyes. Retake in even light.", "obstruction")
        accessory = analysis.confidence_masks[5].numpy_view()
        if accessory.shape != (H,H) or not np.isfinite(accessory).all():
            raise Reject("Could not check your eyes. Retake in even light.", "obstruction")
        return analysis

    def prepare(self, im, *, turned=False, allow_turn=False, return_masks=False, workers=None,
                turn_degrees=24., profile_input=False):
        h, w = im.shape[:2]
        preview = cv.resize(im,(64,64),interpolation=cv.INTER_AREA)
        if preview.max()<24:
            raise Reject("It’s too dark. Face a soft light and retake.", "too_dark")
        if preview.min()>238:
            raise Reject("Too much glare. Move away from direct light and retake.", "glare")
        candidates = self.detector.process(cv.cvtColor(im, cv.COLOR_BGR2RGB)).detections
        if not candidates:
            brighter = cv.LUT(im, ((np.arange(256)/255)**.65*255).astype(np.uint8))
            candidates = self.detector.process(cv.cvtColor(brighter, cv.COLOR_BGR2RGB)).detections
        if not candidates:
            raise Reject("No clear face found. Move closer and face the light.", "no_face")
        isolated = False
        try:
            if len(candidates) != 1:
                raise Reject("Several faces found. Keep just one person in view.", "multiple_faces")
            p, side = self._locate(im, candidates)
        except Reject as exc:
            if exc.code != "multiple_faces":
                raise
            recovered = isolate_foreground(im,candidates,self.detector,self.mesh,self.segment)
            if recovered is None:
                raise
            im,p,side = recovered
            check_distance(side,min(h,w))
            isolated = True
        max_turn = 68 if turned and profile_input else (40 if turned else (44 if allow_turn else 32))
        if abs(yaw(p)) > max_turn:
            raise Reject("Turn toward the camera so both eyes are visible.", "pose")
        if min(distance(p,234,454),distance(p,10,152),distance(p,468,473)) < 12:
            raise Reject("Move closer and keep both eyes visible.", "too_far")
        eye_points = p[[33,263,468,473],:2]
        if np.any(eye_points < 2) or np.any(eye_points >= [w-2,h-2]):
            raise Reject("Centre your face and keep both eyes inside the picture.", "clipped")
        eye = p[[468,473], :2].mean(axis=0)
        roll = math.degrees(math.atan2(*(p[473,:2]-p[468,:2])[::-1]))
        if turned and profile_input and abs(yaw(p)) > 40:
            # At a steep angle the hidden eye cannot specify head roll reliably.
            roll = float(np.clip(roll, -5., 5.))
        scale = min(254 / distance(p,234,454), 328 / distance(p,10,152))
        matrix, scale = studio_alignment(eye, roll, scale, h)
        if turned and profile_input:
            # Leave room for the near ear. The iris midpoint moves towards
            # the nose as yaw increases. Reframe once in the capture transform.
            cheeks = p[[234,454],:2].mean(axis=0)
            offset = float(matrix[0,:2] @ (eye-cheeks))
            matrix[0,2] += float(np.clip(offset, -56, 56))
        base = cv.warpAffine(im, matrix, (H,H), flags=cv.INTER_CUBIC, borderValue=(255,)*3)
        p[:, :2] = cv.transform(p[None,:,:2], matrix)[0]
        p[:,2] *= scale
        base, exposure = adjust_exposure(base)
        edge = source_bottom(matrix,h)
        if edge is not None:
            exposure["source_bottom_px"] = edge
        # Identify existing eyewear before allocating a turn. Otherwise the
        # GPU synthesizes two views of the old glasses and discards both.
        # Segmentation and recognition run on different CPU models.
        pending = workers.submit(self._segment_input,base) if workers else None
        try:
            ref = self.feature(base,p)
        finally:
            analysis = pending.result() if pending else self._segment_input(base)
        standard = (workers and turn_degrees is not None and return_masks and allow_turn
                    and abs(yaw(p))<=32 and self.studio.device == "cuda")
        turns = None
        accessory = analysis.confidence_masks[5].numpy_view()
        if accessory[245:360,220:420].mean() > .075:
            error = Reject("Remove existing eyewear or obstructions and retake the photo.", "obstruction")
            mask = frame_mask(accessory,p) if allow_turn and abs(yaw(p))<=22 else None
            if mask is None:
                raise error
            clean = self.cleaner.apply(base,mask)
            # The cleaned plate must pass all of the original checks. Its
            # segmentation can overlap the mesh, embedding and neural pair.
            pending = workers.submit(self._segment_input,clean) if workers else None
            try:
                new_points = self.landmarks(clean)
                score = float(ref @ self.feature(clean,new_points))
                if standard:
                    turns = self.studio.turns(clean,preserve_front=abs(yaw(new_points))<6,
                                              turn_degrees=turn_degrees)
            finally:
                recheck = pending.result() if pending else self._segment_input(clean)
            shift = np.linalg.norm(new_points[[468,473],:2]-p[[468,473],:2],axis=1).max()
            remaining = recheck.confidence_masks[5].numpy_view()
            residual = float(remaining[245:360,220:420].mean())
            if (not np.isfinite(new_points).all() or not math.isfinite(score) or score<.65 or
                    not math.isfinite(shift) or shift>7 or abs(yaw(new_points)-yaw(p))>6 or residual>.075):
                raise error
            exposure["frame_recovery"] = dict(cosine=round(score,4), eye_shift_px=round(float(shift),2),
                                              residual=round(residual,4), pixels=int(mask.sum()))
            base,p,analysis = clean,new_points,recheck
        elif standard:
            turns = self.studio.turns(base,preserve_front=abs(yaw(p))<6,turn_degrees=turn_degrees)
        angle = yaw(p)
        info = dict(**exposure, isolated_foreground=isolated, yaw=round(angle,1),
                    intermediate_pose=allow_turn and abs(angle)>32,
                    roll=round(roll,1), face_px=round(side))
        if return_masks:
            # Bind masks to the exact pixels that passed the obstruction gate.
            # Keep them local to the request and out of the serializable report.
            return base, p, ref, info, FrontAnalysis(base, analysis.confidence_masks, turns)
        return base, p, ref, info

    def finish(self, im, *, front_masks=None, segmenter=None):
        if front_masks is not None and front_masks.source is im:
            masks = front_masks.masks
        else:
            rgb = cv.cvtColor(im,cv.COLOR_BGR2RGB)
            model = self.segment if segmenter is None else segmenter
            result = model.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            masks = result.confidence_masks
        bg = masks[0].numpy_view()
        _, labels = cv.connectedComponents((bg<.80).astype(np.uint8))
        person = labels[H//2,H//2]
        if person == 0:
            raise Reject("Use a plain background and keep the face clear.")
        alpha = cv.GaussianBlur(np.clip((.85-bg)/.68,0,1)*(labels==person),(0,0),1.5)
        cloth = cv.GaussianBlur(np.clip((masks[4].numpy_view()-.12)/.68,0,1),(0,0),2)
        # Crop only after connected components and both blurs to keep edge pixels.
        crop = slice((H-W)//2,(H+W)//2)
        im = im[:,crop]
        alpha, cloth = alpha[:,crop].copy(), cloth[:,crop].copy()
        hair = masks[1].numpy_view()[:,crop].copy()
        skin = masks[2].numpy_view()[:,crop] + masks[3].numpy_view()[:,crop]
        refine_shoulders(alpha, bg[:,crop], masks[4].numpy_view()[:,crop], hair, skin)
        gray = cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        refine_collar(cloth, gray, masks[2].numpy_view()[:,crop], hair, masks[3].numpy_view()[:,crop])
        dark = 19 + gray.astype(np.float32)*.15
        complete_shirt_edges(alpha, cloth, dark, hair, skin)
        white, color = 255*(1-alpha), 1-cloth
        # Preserve float32 operation order while reusing two single-channel buffers.
        channels = cv.split(im)
        blend, dye = np.empty_like(dark), np.empty_like(dark)
        for channel,tint in zip(channels,np.float32([1.09,1.02,1])):
            np.multiply(channel,color,out=blend)
            np.multiply(dark,tint,out=dye)
            dye *= cloth
            blend += dye
            blend *= alpha
            blend += white
            np.clip(blend,0,255,out=blend)
            channel[:] = blend
        return cv.merge(channels), hair, skin

    def _parallel_portraits(self, images, ref, workers, *, front_masks=None):
        # Lease the second mesh, segmenter and recognizer until the worker
        # exits. A rejection must also join before verification can reuse them.
        side = self.profile_readers()[1]
        other = workers.submit(side.portrait, images[-1], ref)
        try:
            first = [self.portrait(im, ref, front_masks=front_masks if i == 0 else None)
                     for i, im in enumerate(images[:-1])]
            return [*first, other.result()]
        finally:
            wait([other])

    def portraits(self, base, p, ref, *, front_masks=None, workers=None, turn_degrees=24.):
        if abs(yaw(p))>32:
            # A large jump in one pass loses the far eye. Use one bounded
            # intermediate pose, and check it against the original reference.
            spans = distance(p,33,133),distance(p,362,263)
            if (min(spans)<max(18,.45*max(spans)) or distance(p,468,473)<65 or
                    min(distance(p,159,145),distance(p,386,374))<5):
                raise Reject("Turn toward the camera so both eyes are visible.", "pose")
            shift = .5*(p[[468,473],0].mean()-p[[234,454],0].mean())
            centered = cv.warpAffine(base,np.float32([[1,0,shift],[0,1,0]]),(H,H),borderValue=(255,)*3)
            base = self.studio.turns(centered,False,intermediate=True)[0]
            p = self.landmarks(base)
            score = float(ref @ self.feature(base,p))
            if not math.isfinite(score) or score<.65 or abs(yaw(p))>17:
                raise Reject("Turn toward the camera so both eyes are visible.", "pose")
        images = front_masks.turns if front_masks is not None and front_masks.source is base else None
        if images is None:
            images = self.studio.turns(base, preserve_front=abs(yaw(p))<6, turn_degrees=turn_degrees)
        # A skewed starting pose can exhaust the motion cap on the far turn.
        # Re-anchor wide inspection to the same generated front, after verifying
        # its landmarks and likeness against the actual uploaded photo.
        if turn_degrees > 31 and images[0] is not base and abs(yaw(p)) > 12:
            front_points = self.landmarks(images[0])
            similarity = float(ref @ self.feature(images[0],front_points))
            if math.isfinite(similarity) and similarity >= .65 and abs(yaw(front_points)) <= 9:
                images = self.studio.turns(images[0],preserve_front=True,turn_degrees=33.)
            else:
                raise Reject("Look straight at the camera for wider turns.", "front_pose")
        if workers and self.studio.device == "cuda":
            front, a, b = self._parallel_portraits(images, None, workers, front_masks=front_masks)
        elif front_masks is None:
            front, a, b = [self.portrait(im,None) for im in images]
        else:
            # Engine serializes requests. Give the one worker its own segmenter,
            # join it even on rejection, and keep all face models on this thread.
            if self._side_segment is None:
                self._side_segment = self._new_segmenter()
            with ThreadPoolExecutor(max_workers=1) as pool:
                side = pool.submit(self.finish,images[2],segmenter=self._side_segment)
                front = self.portrait(images[0],None,front_masks=front_masks)
                a = self.portrait(images[1],None)
                b = self._measure_portrait(side.result(),None)
        views = [front, *sorted([a,b],key=lambda v: v.angle)]
        # A retry compares candidates at analysis exposure. For an ordinary
        # pair, embed once on the display image just before verification.
        if views[1].angle > -17 or views[2].angle < 17:
            def measure(i,reader):
                v = views[i]
                v.identity = float(ref @ reader.feature(v.image,v.points))
            map_views(self,workers,measure)
        return views, images[0]

    def recover_turn(self, source, views, ref, *, boost=False, workers=None):
        """Re-anchor an under-rotated far view to the verified frontal crop once."""
        retry = self.studio.turns(source, preserve_front=True, turn_degrees=30. if boost else 24.)
        if workers and self.studio.device == "cuda":
            turns = self._parallel_portraits(retry[1:], ref, workers)
        elif workers and self._side_segment is not None:
            other = workers.submit(self.finish,retry[2],segmenter=self._side_segment)
            try:
                a = self.portrait(retry[1],ref)
            finally:
                wait([other])
            turns = [a,self._measure_portrait(other.result(),ref)]
        else:
            turns = [self.portrait(im,ref) for im in retry[1:]]
        turns.sort(key=lambda v:v.angle)
        for idx,sign in ((1,-1),(2,1)):
            old, candidate = views[idx], turns[idx-1]
            # A view below the pose floor may score highly just because it
            # repeats the input. Compare scores only for usable first turns.
            floor = max(.55,old.identity-.06) if sign*old.angle >= 10 else .55
            if (sign*old.angle < 17 and
                    abs(sign*candidate.angle-24) < abs(sign*old.angle-24) and
                    candidate.identity>=floor and
                    10<=sign*candidate.angle<=36):
                views[idx] = candidate
