"""Local inspection of photographed temple hardware. Never generate a hole pattern."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math

import cv2 as cv
import numpy as np

from .face import Reject, read_photo


@dataclass
class SidePanel:
    strip: np.ndarray
    arm: np.ndarray
    holes: int
    arm_position: float


def extract_panel(photo):
    """Identify a vertical group of actual perforations on the *near* endpiece.

    The opposite temple, lettering, bright screws and a horizontal line of
    highlights can also contain white islands. Require a narrow column with
    substantial support both above and below the arm before sampling any metal.
    """
    if min(photo.shape[:2]) < 480:
        return None
    side = cv.resize(photo,(1024,1024),interpolation=cv.INTER_AREA)
    white = (side.min(axis=2)>175).astype(np.uint8)
    _, _, stats, centres = cv.connectedComponentsWithStats(white,connectivity=4)
    x,y,w,h,n = stats.T
    small = ((w>=3)&(h>=4)&(w<=19)&(h<=32)&(n>.42*w*h)
             &(x>655)&(x<950)&(y>220)&(y<800))
    if small.sum()<36:
        return None
    median = np.median(centres[small,0])
    keep = small & (np.abs(centres[:,0]-median)<64)
    holes = stats[keep]
    if len(holes)<36 or np.ptp(holes[:,1])<350:
        return None
    # The largest vertical interruption in the perforations is the arm.
    above = holes[holes[:,1]<470]
    below = holes[holes[:,1]>490]
    if len(above)<15 or len(below)<12:
        return None
    upper = np.max(above[:,1]+above[:,3])
    lower = np.min(below[:,1])
    if not 22 < lower-upper < 98:
        return None
    # Trace the two curving edges from the outermost holes in local bands.
    # Only their coordinates are interpolated. All colour and coverage are
    # sampled from this product photograph, including irregular apertures.
    rows = np.arange(holes[:,1].min(), np.max(holes[:,1]+holes[:,3])+1)
    anchors = []
    for r in rows[::22]:
        band = holes[np.abs(holes[:,1]+holes[:,3]/2-r)<32]
        if len(band)>=2:
            anchors.append((r,band[:,0].min()-6,np.max(band[:,0]+band[:,2])+8))
    if len(anchors)<12:
        return None
    r,lo,hi = np.float32(anchors).T
    edges = [np.interp(rows,r,edge)[:,None] for edge in (lo,hi)]
    u = np.linspace(0,1,80,dtype=np.float32)
    xs = edges[1]*(1-u)+edges[0]*u
    ys = np.broadcast_to(rows[:,None],xs.shape)
    panel = cv.remap(side,xs.astype('f'),ys.astype('f'),cv.INTER_LINEAR)
    alpha = np.clip((200.-panel.min(axis=2))/85.,0,1).astype('f')
    # Undo white studio matting on partially covered edge pixels.
    premul = np.clip(panel.astype('f')-255*(1-alpha[:,:,None]),0,255*alpha[:,:,None])
    strip = np.dstack([premul,alpha])
    # Sample the lower, in-focus arm from the same image. The old generic
    # topmost strip can follow the folded far arm and its printed text.
    centre = (upper+lower)/2
    end = round(median+84)
    cols = np.arange(110,end)
    yc = centre+.014*(end-cols)
    height = round((lower-upper)*.82)
    ay = yc[None,:]+np.linspace(-.5,.5,height)[:,None]*(height-1)
    arm = cv.remap(side,np.broadcast_to(cols,ay.shape).astype('f'),ay.astype('f'),cv.INTER_LINEAR)
    if (arm.min(axis=2)<165).mean()<.55:
        return None
    return SidePanel(strip,cv.resize(arm,(420,16),interpolation=cv.INTER_AREA),
                     len(holes),float((centre-rows[0])/(len(rows)-1)))


def _revision(path):
    # Stream the photo without retaining full input files in the LRU.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


@lru_cache(maxsize=16)
def _load(path, revision):
    try:
        return extract_panel(read_photo(path.read_bytes()))
    except (Reject, cv.error, OSError):
        return None


def panel_for(frame):
    if (frame.temple is None or frame.temple.parent != frame.front.parent
            or frame.temple.is_symlink()):
        return None
    try:
        revision = _revision(frame.temple)
    except OSError:
        return None
    return _load(frame.temple,revision)


_TAPER = .54


class OuterAccent(tuple):
    """High-resolution strip and visibility with its measured ear-to-hinge width."""

    def __new__(cls, rgb, alpha, taper, broad):
        result = super().__new__(cls, (rgb, alpha))
        result.taper = taper
        result.broad = broad
        return result

    def oriented(self):
        return OuterAccent(orient_inscription(self[0]), self[1], self.taper, self.broad)


def _sample_outer(photo, start, stop, broad):
    # Estimate outlines in stable coordinates, sample the original photograph
    # once. The same texel centres drive the portrait and its enlarged detail.
    depth = stop - start + 1
    reference = np.median(depth[-120:])
    inset = np.minimum(2, depth * .12)
    h = int(np.clip((reference - 4) / 2, 12 if broad else 4, 45))
    cols = (np.arange(472, dtype=np.float32) + 380.5) * (photo.shape[1] / 1000) - .5
    y = np.linspace(start + inset, stop - inset, 2*h, dtype=np.float32)
    y = (y + .5) * (photo.shape[0] / 320) - .5
    rgb = cv.remap(photo, np.broadcast_to(cols, y.shape), y, cv.INTER_LINEAR)
    value = rgb.min(2)
    if broad and ((value < 120).mean() < .79 or (value > 235).mean() > .12):
        return None
    if not broad and ((value > 235).mean() > .025 or (value > 235).mean(0).max() > .4):
        return None
    detail = OuterAccent(rgb, np.ones(y.shape, 'f'), (depth / reference).astype('f'), broad)
    return cv.resize(rgb, (236, h), interpolation=cv.INTER_AREA), detail


def _separate_arm(photo):
    """Follow the lower outer bar when two full-length arms have clear separation."""
    if photo.shape[0] < 180 or photo.shape[1] < 640:
        return None
    side = cv.resize(photo, (1000, 320), interpolation=cv.INTER_AREA)[:, 380:852]
    value = side.min(2)
    material = (value < 225).astype(np.uint8)
    material = cv.morphologyEx(material, cv.MORPH_CLOSE, np.ones((5, 1), 'uint8'))
    y = np.arange(len(material))[:, None]
    bottom = len(material) - 1 - material[::-1].argmax(0)
    top = np.where((material == 0) & (y < bottom), y, -1).max(0) + 1
    upper = np.where((material != 0) & (y < top), y, -1).max(0)
    # A diagonal earpiece may cross the left edge. It cannot span the
    # shaft like the second arm of a studio side view.
    valid = (upper >= 0) & (top - upper > 8) & (bottom - top >= 10) & (bottom - top < 85)
    # Reflections down a single pale arm can split it into two lines.
    # Require a substantial studio gap and reject local contour jumps.
    gap = value[(top + upper) // 2, np.arange(len(top))]
    if np.median(top - upper) < 28 or np.median(gap) < 247:
        return None
    for edge in (top, bottom):
        runs = np.lib.stride_tricks.sliding_window_view(np.pad(edge, 18, mode="reflect"), 37)
        valid &= abs(edge - np.median(runs, axis=1)) <= 5
    if valid.mean() < .82:
        return None
    x = np.arange(len(top))
    # Ignore narrow floor reflections that run below the real arm.
    # Medians in broad windows tolerate long scratches and inlays.
    for edge in (top, bottom):
        centres = [80, 236, 392]
        anchor = [np.median(edge[c-80:c+80]) for c in centres]
        valid &= abs(edge - np.interp(x, centres, anchor)) < 16
    if valid.mean() < .70:
        return None
    edges = []
    for edge in (top, bottom):
        curve = np.interp(x, x[valid], edge[valid]).astype('f')
        curve = cv.GaussianBlur(curve[None], (17, 1), 3)[0]
        if np.abs(np.diff(curve)).max() > .8:
            return None
        edges.append(curve)
    return _sample_outer(photo, *edges, broad=False)


def _outer_strip(photo):
    """Separate overlapping dark temples using the long highlight between them."""
    if photo.shape[0] < 180 or photo.shape[1] < 640:
        return None
    strip = cv.resize(photo, (1000, 320), interpolation=cv.INTER_AREA)[:, 380:852]
    value = strip.min(axis=2)
    dark = value < 120
    bottom = 319 - dark[::-1].argmax(0)
    top = dark.argmax(0)
    # Locate the last bright separator in the top portion of a broad
    # strip. A small logo or screw must never become the new boundary.
    y = np.arange(320)[:, None]
    span = bottom - top
    line = (value > 146) & (y > top + 3) & (y < top + .38*span)
    seam = np.where(line, y, -1).max(0)
    valid = (seam > 0) & (bottom-seam >= 30) & (bottom-seam < 108)
    if valid.mean() < .78:
        # A single tapered arm may have no second bar along its top. Its
        # tail can overlap the *other* temple for the first few columns.
        # Trace its own underside instead of sampling a fixed-height strip.
        if (np.median(span[-100:]) < 46 or np.median(span[:100]) >
                .72*np.median(span[-100:]) or dark.mean(0).min() == 0):
            return None
        # Bright metal inlays can reach the edges. Reject columns whose
        # outline jumps into the decoration or into the projecting hinge.
        # Interpolate only the contour, never the sampled catalogue colours.
        seam = top.copy()
        valid = (span >= 14) & (span < 110)
        # The far earpiece forms a diagonal below the start of the taper.
        # Follow only the first connected dark section before that gap.
        gap = (value > 225) & (y > top+12) & (y < bottom-4)
        first = np.where(gap, y, 320).min(0)
        bottom = np.where(np.arange(len(top)) < 105, np.minimum(first-1, bottom), bottom)
        if valid.mean() < .90:
            return None
        for edge in (seam, bottom):
            runs = np.lib.stride_tricks.sliding_window_view(np.pad(edge, 22, mode="reflect"), 45)
            valid &= np.abs(edge-np.median(runs, axis=1)) <= 5
        # Extrapolate at most the final 7% where the front rim starts.
        valid[-32:] = False
        if valid.mean() < .65:
            return None
    elif np.median(span) < 56:
        return None
    def trace(values):
        x = np.arange(len(values))
        curve = np.interp(x, x[valid], values[valid]).astype(np.float32)
        return cv.GaussianBlur(curve[None], (25, 1), 5)[0]
    start, stop = trace(seam)+2, trace(bottom)-2
    if np.max(np.abs(np.diff(start))) > .8 or np.max(np.abs(np.diff(stop))) > .8:
        return None
    return _sample_outer(photo, start-2, stop+2, broad=True)


def orient_inscription(rgb):
    """Keep an enclosed run of bright lettering readable on the mirrored arm."""
    gray = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    _, _, stats, _ = cv.connectedComponentsWithStats((gray>137).astype(np.uint8))
    x, y, width, height, area = stats[1:].T
    glyph = ((x > .55*w) & (y > .20*h) & (y+height < .80*h)
             & (height >= .08*h) & (height < .35*h) & (width < .09*w) & (area > 6))
    if glyph.sum() < 4:
        return rgb
    x0, x1 = x[glyph].min()-2, (x+width)[glyph].max()+2
    y0, y1 = y[glyph].min()-2, (y+height)[glyph].max()+2
    if x1 >= w or x1-x0 < 3*(y1-y0):
        return rgb
    out = rgb.copy()
    out[y0:y1,x0:x1] = rgb[y0:y1,x0:x1][:,::-1]
    return out


@lru_cache(maxsize=32)
def _load_outer(path, revision):
    from .catalog import crop, _fallback_arm
    try:
        side = crop(path)
        result = _outer_strip(side) or _separate_arm(side)
        return result if result is not None else (_fallback_arm(side), None)
    except (Reject, cv.error, OSError):
        return None, None


def arm_source(frame):
    """Share the same photographed surface between catalogue and preview."""
    path = frame.temple
    if path is None or path.parent != frame.front.parent or path.is_symlink():
        return None, None
    try:
        revision = _revision(path)
    except OSError:
        return None, None
    return _load_outer(path, revision)


def outer_strip_for(frame):
    arm, detail = arm_source(frame)
    return (arm, detail) if detail is not None else None


def side_layers(frame, arm):
    if getattr(frame, "temple", None) is None:
        return None, None
    panel = panel_for(frame)
    if panel is not None:
        return panel, None
    _, detail = arm_source(frame)
    return None, detail if detail is not None else accent_for(frame, arm)


def arm_u(x, width):
    """Sample the same longitudinal coordinate at portrait and detail resolution."""
    return _TAPER*x/(1-(1-_TAPER)*x/max(1,width-1))


@lru_cache(maxsize=16)
def _load_accent(path, revision, height):
    from .catalog import crop
    try:
        side = crop(path)
    except (Reject, cv.error, OSError):
        return None
    # Register to the exact 500 x 160 catalogue cutout, but sample colours
    # directly from the full side photograph at twice the strip resolution.
    if side.shape[1] < 750 or side.shape[0] < 240:
        return None
    m = cv.resize(side,(500,160))[:,190:426].min(2) < 225
    if m.any(0).mean() <= .8:
        return None
    top = cv.medianBlur(m.argmax(0).astype('uint8')[None,:],11)
    top = cv.GaussianBlur(top.astype('f'),(11,1),2.5)[0]
    v,u = (np.indices((2*height,472),dtype='f')+.5)/2
    x = (u+190)*side.shape[1]/500-.5
    y = (v+np.interp(u-.5,np.arange(236),top))*side.shape[0]/160-.5
    rgb = cv.remap(side,x,y.astype('f'),cv.INTER_CUBIC)
    # Exclude the white studio backdrop, edge highlights and long slits.
    _, labels, stats, _ = cv.connectedComponentsWithStats((rgb.min(2)>150).astype('uint8'))
    x,y,w,h,n = stats.T
    keep = (x>=3)&(y>=2)&(x+w<470)&(y+h<2*height-1)&(n>40)&(h>=.36*height)
    if not keep.any():
        return None
    # Replace the soft footprint too, so there is only one visible accent.
    alpha = cv.dilate(keep[labels].astype('f'),np.ones((9,9),np.uint8))
    return rgb, cv.GaussianBlur(alpha,(9,9),1.5)


def accent_for(frame, arm):
    """Return photographed inlays only for a valid dark catalogue strip."""
    if (not isinstance(arm,np.ndarray) or arm.dtype!=np.uint8 or arm.shape[1:]!=(236,3)
            or not 8<=len(arm)<=45 or (arm.min(2)<120).mean()<.5):
        return None
    path = frame.temple
    if path is None or path.parent != frame.front.parent or path.is_symlink():
        return None
    try:
        revision = _revision(path)
    except OSError:
        return None
    return _load_accent(path,revision,len(arm))


def _place_accent(accent, transform, image, close, arm, rim, lens, x, y, k):
    rgb, alpha = accent
    width = rgb.shape[1]//2
    # Restrict the inverse warp to the projected mark, including its feather.
    a,b,w,h = cv.boundingRect((alpha>.001).astype('uint8'))
    corners = np.float32([[[a,b],[a+w,b],[a+w,b+h],[a,b+h]]])/2
    u = corners[:,:,0]
    if not isinstance(accent, OuterAccent):
        u /= _TAPER+(1-_TAPER)*u/(width-1)
    if not np.isfinite(transform).all() or abs(np.linalg.det(transform)) < 1e-12:
        return
    a,b,w,h = cv.boundingRect(cv.perspectiveTransform(corners,transform))
    x0,y0 = max(a-3,x),max(b-3,y)
    x1,y1 = min(a+w+3,x+close.shape[1]//k),min(b+h+3,y+close.shape[0]//k)
    if x1<=x0 or y1<=y0:
        return
    part = np.s_[y0:y1,x0:x1]
    visible = (arm[part]>=250)&(rim[part]<.02)&(lens[part]<.02)
    if not visible.any():
        return
    gy,gx = (np.indices(((y1-y0)*k,(x1-x0)*k),dtype='f')+.5)/k-.5
    uv = cv.perspectiveTransform(np.dstack([gx+x0,gy+y0]),np.linalg.inv(transform))
    if isinstance(accent, OuterAccent):
        # The portrait uses the same affine shaft and measured taper.
        sx = 2 * uv[:, :, 0] + .5
        mid = (len(rgb) // 2 - 1) * .5
        depth = cv.remap(accent.taper[None, :].astype('f', copy=False), sx,
                         np.zeros_like(sx), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        uv[:, :, 1] = mid + (uv[:, :, 1] - mid) / np.maximum(depth, .05)
    else:
        sx = 2*arm_u(uv[:,:,0],width)+.5
    sy = 2*uv[:,:,1]+.5
    mask = cv.remap(alpha,sx,sy,cv.INTER_LINEAR)
    mask *= cv.resize(visible.astype('f'),mask.shape[::-1],interpolation=cv.INTER_NEAREST)
    patch = close[(y0-y)*k:(y1-y)*k,(x0-x)*k:(x1-x)*k]
    source = cv.remap(rgb,sx,sy,cv.INTER_CUBIC)
    patch[:] = np.rint(patch+(source.astype('f')-patch)*mask[:,:,None]).clip(0,255).astype('uint8')
    # Derive the main view from the same pixels rather than overlaying a
    # second bright mark. Stay strictly inside the original visible arm.
    changed = mask.reshape(y1-y0,k,x1-x0,k).max(axis=(1,3))>0
    small = cv.resize(patch,(x1-x0,y1-y0),interpolation=cv.INTER_AREA)
    image[part][changed] = small[changed]


def place_panel(panel, opacity, transform, angle, left, frame_height, hinge=None):
    """Register the strip just behind the outer rim at four samples/pixel."""
    h,w=opacity.shape
    mask = opacity>.38
    edge = np.argmax(mask if left else mask[:,::-1],axis=1).astype('f')
    if not left:
        edge = w-1-edge
    # Ignore the projecting hinge tab. Continue the rim behind that tab.
    ys = np.arange(h,dtype='f')
    ok = mask.any(axis=1) & (ys>.03*h) & (ys<.965*h)
    outside = np.minimum(edge,w-1-edge)
    ok &= outside>.04*w
    if ok.sum()<.48*h:
        return None
    edge = np.interp(ys,ys[ok],edge[ok]).astype('f')
    edge = cv.GaussianBlur(edge[None,:],(13,1),2.5)[0]
    sign = -1 if left else 1
    # Perspective compresses the shield in the side direction. The side
    # photo and turned portrait use the same physical top-to-bottom scale.
    depth = .17*frame_height*abs(math.sin(angle))
    if depth<2:
        return None
    corners=cv.perspectiveTransform(np.stack([edge,ys],axis=1)[None],transform)[0]
    pad = math.ceil(depth+5)
    x0,y0 = np.floor(corners.min(axis=0)).astype(int)-pad
    x1,y1 = np.ceil(corners.max(axis=0)).astype(int)+pad
    if (x1-x0)*(y1-y0)>160000:
        return None
    k=4
    gx,gy=np.meshgrid(x0+(np.arange((x1-x0)*k)+.5)/k-.5,
                      y0+(np.arange((y1-y0)*k)+.5)/k-.5)
    src=cv.perspectiveTransform(np.dstack([gx,gy]).astype('f'),np.linalg.inv(transform))
    sx,sy=src.transpose(2,0,1)
    ry=np.clip(np.rint(sy).astype(int),0,h-1)
    v=(sy/h-.055)/.89
    # The side and front photographs can have different camera elevations.
    # Register the photographed crossbar to the visible hinge so it does
    # not appear as a second disconnected bar below the rendered arm.
    if hinge is not None:
        t = (hinge[1]/h-.055)/.89
        if not .1 < t < .9:
            return None
        v = np.where(v<t, v*panel.arm_position/t,
                     panel.arm_position+(v-t)*(1-panel.arm_position)/(1-t))
    # Follow the curvature at the top and bottom without extending past
    # the photographed end of the shield.
    taper=np.clip(np.minimum(v*7,(1-v)*5),0,1)
    dx=(sx-edge[ry])*sign
    scale=np.abs(transform[0,0]-gx*transform[2,0])/np.maximum(.1,1+sx*transform[2,0])
    u=(dx*scale+1.9)/(depth*(.32+.68*taper)+1.9)
    sh,sw=panel.strip.shape[:2]
    rgba=cv.remap(panel.strip,np.float32(u*(sw-1)),np.float32(v*(sh-1)),cv.INTER_LINEAR)
    return int(x0),int(y0),rgba


def detail_crop(image, arm, rim, lens, layer, support, *, accent=None, arm_transform=None):
    """Produce a hinge-to-ear close-up and composite the same layer at 1x."""
    x,y,w,h=cv.boundingRect((arm>=90).astype('uint8'))
    if not w:
        return None, False
    visible = False
    H,W=image.shape[:2]
    width=min(W,max(190,w+98))
    height=min(H,max(148,round(width*.67)))
    x=max(0,min(W-width,round(x+w/2-width/2)))
    y=max(0,min(H-height,round(y+h/2-.36*height)))
    if layer is not None:
        _,oy,rgba = layer
        y=max(0,min(H-height,round(oy+rgba.shape[0]/8-height/2)))
    k=4
    box=np.s_[y:y+height,x:x+width]
    close=cv.resize(image[box],(width*k,height*k),interpolation=cv.INTER_CUBIC)
    if layer is None and accent is not None and arm_transform is not None:
        _place_accent(accent,arm_transform,image,close,arm,rim,lens,x,y,k)
    if layer is not None:
        ox,oy,rgba=layer
        x0,y0=max(ox,x),max(oy,y)
        x1,y1=min(ox+rgba.shape[1]//k,x+width),min(oy+rgba.shape[0]//k,y+height)
        if x1>x0 and y1>y0:
            part=np.s_[y0:y1,x0:x1]
            patch=rgba[(y0-oy)*k:(y1-oy)*k,(x0-ox)*k:(x1-ox)*k]
            original=close[(y0-y)*k:(y1-y)*k,(x0-x)*k:(x1-x)*k]
            # The arm and the lens are both in front of the photographed
            # shield. Its holes stay transparent to skin, hair and shadow.
            cover=np.maximum.reduce([arm[part]/np.float32(255),rim[part],lens[part]])
            visibility=(1-cv.resize(cover,(patch.shape[1],patch.shape[0])))[:,:,None]
            change=visibility*(patch[:,:,:3]-original*patch[:,:,3:])
            original[:]=np.clip(original+change,0,255).astype('uint8')
            delta=cv.resize(change,(x1-x0,y1-y0),interpolation=cv.INTER_AREA)
            visible = np.count_nonzero(np.any(abs(delta)>2,axis=2)) > 20
            support[part] |= np.any(delta!=0,axis=2)
            image[part]=np.clip(np.rint(image[part]+delta),0,255).astype('uint8')
    return close, visible
