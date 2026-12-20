"""Resolve a trusted PID directory, sizes and product photographs."""
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from .face import Reject, read_photo

SIZE_BANDS = ("Extra Narrow", "Narrow", "Medium", "Wide", "Extra Wide")

@dataclass
class Frame:
    pid: str
    front: Path
    temple: Path | None
    width: float | None
    label: str | None
    alternatives: tuple[Path,...] = ()
    temple_length_mm: float | None = None

    @property
    def band(self):
        return self.label if self.label in SIZE_BANDS else None

    @property
    def label_kind(self):
        if self.band:
            return "band"
        if self.label == "Medium/Wide":
            return "ambiguous"
        if self.label == "Teens" or re.fullmatch(r"\d+-\d+ yrs", self.label or ""):
            return "age"
        return "unknown"


def _measurement(value, low, high):
    try:
        mm = float(value)
    except (TypeError, ValueError):
        return None
    return mm if low <= mm <= high else None


def catalog(root, sizes=None):
    root = Path(root).resolve()
    if (root/"AI_Tryon_Synthetic_Data").is_dir():
        root /= "AI_Tryon_Synthetic_Data"
    if not (root/"PID").is_dir():
        raise ValueError("Expected a data directory containing PID/<id>/front.jpg")
    rows = {}
    for file in sizes if sizes is not None else [root/"frame_sizes.csv"]:
        if not Path(file).is_file():
            continue
        with Path(file).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                pid = row.get("pid")
                if not pid or row.get("status", "ok") != "ok":
                    continue
                width = _measurement(row.get("frame_width_mm"), 95, 185)
                temple = _measurement(row.get("temple_length_mm"), 70, 200)
                if width is not None or pid not in rows:
                    rows[pid] = (width, row.get("frame_size_label") or None, temple)
    records = {}
    for d in sorted((root/"PID").iterdir()):
        if d.is_symlink() or not d.is_dir() or not re.fullmatch("[0-9]{1,12}",d.name):
            continue
        photos = sorted((f for f in d.iterdir() if f.suffix.lower() in {".jpg",".jpeg",".webp",".png"}
                         and f.is_file() and not f.is_symlink()), key=lambda f: (
                             "front" not in f.stem.lower(), "ar_studio" not in f.name, f.name))
        if not photos:
            continue
        side = next((f for f in photos if f.stem.lower().endswith("temple")),None)
        candidates = [f for f in photos if "front" in f.stem.lower()][:1]
        if candidates and candidates[0].stem.lower() == "ads_product_src__front":
            # Some ads use "front" for an exploded clip-on diagram and
            # supply the actual base frame as a second shot of this SKU.
            candidates.extend(f for f in photos if f.stem.lower() == "ads_product_src__b")
        if not candidates:
            # Some studios supply the same front/temple pair as a/b. Score
            # the frontal candidate against stock images in product_front.
            named = {f.stem.lower(): f for f in photos}
            if "ads_product_src__a" in named:
                candidates.append(named["ads_product_src__a"])
                side = side or named.get("ads_product_src__b")
            candidates += [f for f in photos if f!=side and f.stem.lower().startswith("stock_") and "_pla" not in f.stem.lower()][:10]
        if candidates:
            width, label, temple = rows.get(d.name, (None, None, None))
            records[d.name] = Frame(d.name, candidates[0], side, width, label,
                                    alternatives=tuple(candidates[1:]), temple_length_mm=temple)
    if not records:
        raise ValueError("No usable frame records")
    return root, records


def crop(file):
    img = read_photo(file.read_bytes())
    if np.mean(img[:10]) < 228:
        # A few studio shots put dark hardware in the light band of a
        # radial gradient. Exclude the connected border shadows and
        # require a single wide isolated product against a bright surround.
        dark = (img.max(2)<125).astype(np.uint8)
        _, components, stats, _ = cv.connectedComponentsWithStats(dark)
        h,w = dark.shape
        candidates = [i for i,(x,y,cw,ch,area) in enumerate(stats) if i and
                      x>0 and y>0 and x+cw<w and y+ch<h and cw>.65*w and
                      .1*cw<ch<.58*cw and area>.025*h*w]
        if len(candidates)!=1:
            raise Reject("Use a product photo on white.")
        component = (components==candidates[0]).astype(np.uint8)
        border = cv.dilate(component,np.ones((9,9),np.uint8))-component
        if np.median(img[border>0]) < 160:
            raise Reject("Use a product photo on white.")
        img[component==0] = 255
    mask = (img.min(2)<230).astype(np.uint8)
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    # Drop detached badges and "polarized" labels, keeping thin rim lines.
    areas = stats[1:,cv.CC_STAT_AREA]
    good = np.where(stats[:,cv.CC_STAT_AREA] >= max(20,mask.size*.00009,areas.max(initial=0)*.018))[0]
    keep = np.zeros(len(stats),np.uint8)
    keep[good[good>0]] = 1
    mask = keep[labels]
    x,y,w,h = cv.boundingRect(mask)
    if w<80 or h<12:
        raise Reject("No clear frame outline.")
    return img[y:y+h,x:x+w]


def product_front(frame):
    ad = frame.front.stem.lower() == "ads_product_src__front"
    if not frame.alternatives and not ad:
        return crop(frame.front)
    # Stock filenames do not encode pose. Prefer a symmetric silhouette to
    # an angled product with a long arm projecting out on one side.
    best, score = None, 0.
    for file in (frame.front,*frame.alternatives):
        try:
            candidate = crop(file)
        except (Reject,OSError):
            continue
        h,w = candidate.shape[:2]
        if not .15 < h/w < .58:
            continue
        small = cv.resize(candidate,(180,80),interpolation=cv.INTER_AREA)
        mask = cv.dilate((small.min(2)<225).astype(np.uint8),np.ones((3,3),np.uint8))
        ratio = np.count_nonzero(mask & mask[:,::-1]) / max(1,np.count_nonzero(mask))
        if ratio < (.85 if ad else .63):
            continue
        # Folded temples can make a front shot more symmetric while cutting
        # both clear openings in two. Look for a bar across the two lens
        # centres with clear glass above and below, so solid tints are exempt.
        coverage = mask[:,np.r_[26:64,116:154]].mean(axis=1)
        folded = (coverage[10:24].min() < .35 and coverage[56:70].min() < .35
                  and np.count_nonzero(coverage[20:60] > .85) >= 4)
        quality = ratio - (.15 if folded else 0.)
        if quality>score:
            best,score = candidate,quality
        if score>.94:
            break
    if best is None:
        raise Reject("No sufficiently frontal catalogue photograph.")
    return best


def _apertures(glass, dist, fallback):
    """Infer the inner rim from visible glass on either side of folded arms."""
    h,w = dist.shape
    mask = cv.morphologyEx(((dist>2)&glass).astype(np.uint8),cv.MORPH_OPEN,
                           cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
    openings = np.zeros_like(mask)
    for start in (0,w//2):
        side = np.s_[:,start:start+w//2]
        contours,_ = cv.findContours(mask[side],cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        outline = cv.convexHull(max(contours,key=cv.contourArea)) if contours else None
        if outline is None or cv.contourArea(outline)<.13*h*w:
            openings[side] = fallback[side]
        else:
            cv.fillConvexPoly(openings[side],outline,1)
    return openings.astype(bool)


def _lower_matte(alpha, untrimmed, value, replace, pale):
    """Restore clipped lower arcs only where the product photo supports them."""
    h,w = alpha.shape
    start = int(.84*h)
    band = value[start:]
    n = len(band)
    yy,xx = np.ogrid[:n,:w]
    center = np.abs(xx % (w//2) - w//4) < .15*w
    # Follow the first photographed edge under the lens, ignoring folded tips.
    first = np.where(band < (247 if pale else 221), yy, n).min(0)
    first = cv.medianBlur(first[None].astype(np.uint8),11)[0].astype(int)
    wide = (alpha>.75).mean() >= .13 or pale
    end = first + (round(.060*h) if wide else 3)
    support = center & (first<n-4) & (yy>=first-1) & (yy<=end) & ~replace[start:]
    # Leave open rims and reflections alone. Require substantial losses
    # on both sides compared with the source matte, not isolated specks.
    old = alpha[start:]
    raw = untrimmed[start:]
    kept = np.where(support,old,0).sum(0)
    lost = np.where(support,raw-old,0).sum(0)
    damaged = (lost>1.5*kept) & (lost>=2)
    if min(np.count_nonzero(b) for b in np.split(damaged,2))<.022*w:
        return
    restore = support & (yy>=int(.9*h)-start) & (yy<n-2)
    if pale:
        # Refuse detached flecks of the ground shadow.
        active = (restore & (raw>.06)) | (old>.06)
        _, labels = cv.connectedComponents(active.astype(np.uint8))
        restore &= np.isin(labels, np.unique(labels[0,old[0]>.06]))
    old[restore] = raw[restore]


def _temple_texture(arm):
    """Keep anti-aliased studio white out of the fill along a dark temple."""
    value = arm.min(2)
    white = (value > 238).astype(np.uint8)
    dark = arm.max(2) < 100
    if len(arm) >= 6 and dark.mean() > .5:
        # A sloping edge alternates between solid and partly white samples.
        # Correct only the last neutral fringe pixel before solid material,
        # never bright details enclosed by it (logos, inlays or openings).
        arm = arm.copy()
        x = np.arange(arm.shape[1])
        for pixels, solid, background in ((arm, dark, white), (arm[::-1], dark[::-1], white[::-1])):
            first = solid.argmax(0)
            inside = np.minimum(first+1, len(arm)-1)
            y = np.maximum(first-1, 0)
            edge = pixels[y,x]
            # Leave a continuous light trim alone. A tapered strip can also
            # expose pure backdrop beyond its photographed boundary.
            clear = (first == 0) | (background[y,x] > 0)
            intermittent = cv.dilate(clear[None].astype(np.uint8), np.ones((1,9),np.uint8))[0] > 0
            exposed = (first >= 2) & (background[np.maximum(y-1,0),x] > 0)
            fringe = ((first > 0) & (first+1 < len(arm)) & solid[inside,x]
                      & intermittent & ((first == 1) | exposed) & (edge.max(1)-edge.min(1) < 24)
                      & (edge.min(1) > pixels[first,x].max(1).astype(int)+40))
            pixels[y[fringe],x[fringe]] = pixels[first[fringe],x[fringe]]
    return cv.inpaint(arm,white,2,cv.INPAINT_NS)


def cutout(frame):
    raw = product_front(frame)
    ratio = raw.shape[0]/raw.shape[1]
    if not .15 < ratio < .58:
        raise Reject("Need a straight-on product view.")
    w,h = 720, round(720*ratio)
    img = cv.resize(raw,(w,h),interpolation=cv.INTER_AREA)
    value = img.min(axis=2)
    # Use a stricter outline than the translucency matte. Even a handful
    # of background shadow pixels can pull a lower corner into the hull,
    # causing real rim pixels to be classified as interior folded arms.
    contrast = np.percentile(value,10)
    ink = value<(204 if contrast<145 else 223)
    # Bound each lens by its own convex envelope. Inside it estimate the
    # transmission per scanline, excluding the folded arms seen through glass.
    inside = np.zeros((h,w), np.uint8)
    for lo,hi in [(int(.035*w),int(.45*w)),(int(.55*w),int(.965*w))]:
        y,x = np.where(ink[:,lo:hi])
        if len(x)<100:
            raise Reject("Could not locate both lenses.")
        cv.fillConvexPoly(inside,cv.convexHull(np.c_[x+lo,y].astype(np.int32)),1)
    # Distances need a background pixel outside the tightly cropped top/bottom.
    dist = cv.distanceTransform(np.pad(inside,1),cv.DIST_L2,5)[1:-1,1:-1]
    core = dist>h*.11
    if core.mean()<.15:
        raise Reject("Check the frame outline.")
    # A folded temple can cover a substantial part of otherwise clear glass.
    mid = np.percentile(img[core],60,axis=0)
    tint = bool(min(mid)<218)
    if tint:
        # Interpolate to the upper/lower rim instead of inserting the middle
        # colour there, which creates a conspicuous stripe on gradients.
        # A floor reflection may extend the lower hull far enough to
        # include a dark rim-only scanline. Never propagate that colour
        # through the rest of the lens.
        valid = np.flatnonzero((dist>.16*h).sum(1)>20)
        if not len(valid):
            valid = np.flatnonzero(core.sum(1)>20)
        samples = np.array([np.percentile(img[i,core[i]],60,axis=0) for i in valid])
        rows = np.array([np.interp(np.arange(h),valid,s) for s in samples.T],np.float32).T
        rows = cv.GaussianBlur(rows[:,None,:],(1,17),0)
        # A tinted lens is a solid region. Opening removes the protruding
        # hinges and joins at the nose from its boundary estimate.
        radius = round(.105*h)
        solid = cv.morphologyEx((value<239).astype(np.uint8),cv.MORPH_OPEN,
                                 cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2),
                                 borderType=cv.BORDER_CONSTANT,borderValue=0)
        dist = cv.distanceTransform(np.pad(solid,1),cv.DIST_L2,5)[1:-1,1:-1]
    else:
        rows = np.full((h,1,3),255,np.float32)
    # Cut short internal diagonal arms without erasing thin metal outer rims.
    yy,xx = np.ogrid[:h,:w]
    outer = (xx<w*.36)|(xx>w*.64)
    replace = (dist > .10*h) | ((dist > .068*h)&outer&(yy>.18*h)&(yy<.81*h))
    pale = not tint and contrast>165
    white,span,kernel = (252.,27,7) if pale else (244.,40,3)
    alpha = np.clip((white-value)/span,0,1).astype(np.float32)
    # Keep highlights enclosed by metal, but suppress the pale studio
    # reflection just below the lower rim.
    fine = pale and (alpha>.75).mean()<.13
    border = None
    if fine:
        alpha = cv.morphologyEx(np.pad(alpha,1),cv.MORPH_CLOSE,
                                np.ones((3,3),np.uint8))[1:-1,1:-1]
    else:
        # The crop touches the hardware. Closing without a transparent
        # margin extends white studio pixels to the edges of that box.
        pad = kernel // 2
        shape = np.ones((kernel, kernel), np.uint8)
        border = cv.morphologyEx(np.pad(alpha, pad), cv.MORPH_CLOSE, shape)[pad:-pad, pad:-pad]
        alpha = cv.morphologyEx(alpha, cv.MORPH_CLOSE, shape)
    # Studio floor reflections are neutral, diffuse and below the rim.
    # Follow the last dark or chromatic pixel in each column so the cut
    # follows the curved rim even on two-tone acetate with a clear bottom.
    if not fine:
        if not tint:
            untrimmed = alpha.copy()
        bottom = value[int(.9*h):]
        chroma = img[-len(bottom):].max(2)-bottom
        threshold = 199 if pale else 155
        if pale:
            # On coloured translucent rims an unusually dark, neutral
            # reflection can survive the pale-material threshold. Require
            # both a wide shadow band and pigment in the rim itself.
            covered = alpha[-len(bottom):]>.65
            shadow = covered & (chroma<=5) & (bottom>=145) & (bottom<threshold)
            if (shadow.sum(0)>=4).mean()>.1 and (covered & (chroma>10)).sum()>.3*covered.sum():
                threshold = 145
        material = (bottom<threshold) | (chroma>5)
        last = np.where(material,np.arange(len(bottom))[:,None],-1).max(0)
        alpha[-len(bottom):][np.arange(len(bottom))[:,None]>last] = 0
    lens = np.clip((dist-.028*h)/(.026*h),0,1).astype(np.float32)
    if tint:
        # Keep the actual rim up to the first glass-coloured pixels. A
        # constant-width inset would erase thin metal and cut thick acetate.
        deviation = np.max(np.abs(img-rows),axis=2)
        glass = np.clip((32-deviation)/24,0,1)
        lens = glass*np.clip(dist/3,0,1)
        # Folded arms enter from the sides in the upper half.
        replace = (dist>.10*h) | (outer & (yy>.18*h) & (yy<.72*h) & (dist>.062*h))
        replace = _apertures(deviation<20,dist,replace) & ((dist>.10*h) | (outer & (yy>.18*h)))
        lens[replace] = 1
        alpha *= 1-lens
    else:
        if (alpha>.75).mean()>=.13:
            replace = _apertures(value>=244,dist,replace)
        else:
            # Double bridges and endpieces bulge beyond the wire. Their
            # convex hull can otherwise cut through the upper and outer
            # rims at precisely the points where they meet the hardware.
            wire = (xx<.07*w)|(xx>.93*w)|((yy<.27*h)&(abs(xx-.5*w)<.135*w))
            replace &= ~wire
        if fine:
            # A pale lens can have a grey horizontal studio reflection
            # below its curved edge. Retain the first fine edge per column.
            # Use the source edge below the folded temple tips. The closed
            # matte can join those tips to the studio shadow.
            lower = (yy>.82*h)&(value<235)
            first = np.where(lower,yy,h).min(axis=0)
            trim = (yy>.95*h)&(yy>first+2)&(value>160)
            # A folded arm tip can also cross the lower search band.
            # Recover only strong, directly photographed edges where a
            # substantial part of the bottom arc would otherwise vanish.
            band = value[-8:]
            missing = (np.where(trim[-8:],0,alpha[-8:]).max(0)<.25) & (band.min(0)<180)
            if missing.mean()>.025:
                # Trace the faint lens edge below the arm, just above
                # the darker floor reflection. Keep the source coverage.
                first = np.where((yy>.9*h)&(value<244),yy,h).min(axis=0)
                trim = (yy>.95*h)&(yy>first+2)&(value>140)
            alpha[trim] = 0
        alpha[replace] = 0
        if not fine:
            _lower_matte(alpha,untrimmed,value,replace,pale)
    img = np.where(replace[:,:,None],rows,img).astype(np.uint8)
    if not tint and np.mean(alpha>.75)<.13:
        # Thin metal and clear lens edges can be narrower than one
        # output pixel. Filter premultiplied colour before minification
        # so background white cannot bleed into the fine wire.
        def smooth(a):
            return cv.GaussianBlur(a,(5,5),.95)
        coverage = smooth(alpha)
        colour = smooth(img*alpha[:,:,None])/np.maximum(coverage[:,:,None],1e-6)
        img = np.where((coverage>.01)[:,:,None],np.clip(colour,0,255),img).astype(np.uint8)
        alpha = np.maximum(alpha,np.minimum(1.,coverage*(1.65 if pale else 1.3)))
    # Limit only the final edge coverage. A few border pixels can flip
    # the thin-wire classification and change the entire lens interior.
    if border is not None:
        for margin in (np.s_[:pad], np.s_[-pad:], np.s_[:, :pad], np.s_[:, -pad:]):
            np.minimum(alpha[margin], border[margin], out=alpha[margin])
    if np.mean(alpha>.75)<.009 or np.mean(alpha>.75)>.52:
        raise Reject("Ambiguous product mask.")
    from .temple import arm_source
    arm, _ = arm_source(frame)
    return img, alpha, lens, arm, tint


def _fallback_arm(side):
    """Conservative fixed strip for narrow wire or uncertain outlines."""
    arm = None
    # The side photo has the hinge on the right. Trace the upper
    # continuous strip and straighten it before mapping onto the ear.
    strip = cv.resize(side,(500,160))[:,190:426]
    m = strip.min(2)<225
    if m.any(0).mean()>.8:
        top = np.argmax(m,axis=0)
        top = cv.medianBlur(top.astype(np.uint8)[None,:],11)[0].astype(int)
        y = np.clip(top[None,:]+np.arange(45)[:,None],0,159)
        arm = strip[y,np.arange(len(top))]
        end = np.where((arm.min(2)<232).mean(1)>.48)[0]
        if len(end):
            gaps = np.flatnonzero((arm.min(2)<232).mean(1)[end[0]:]<.42)
            stop = end[0]+gaps[0] if len(gaps) else len(arm)
            arm = arm[end[0]:max(stop,end[0]+2)]
            # The photographed strip tapers. Reconstruct exposed
            # white backdrop from adjacent texture before warping.
            if len(arm)<2:
                arm = None
            else:
                arm = _temple_texture(arm)
        else:
            arm = None
    return arm
