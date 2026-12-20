"""Project the catalogue rim, side texture, shadow and transmissive lenses."""
from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from .face import W,H,distance


@dataclass
class Render:
    image: np.ndarray
    rim: np.ndarray
    texture: np.ndarray
    support: np.ndarray
    lens: np.ndarray
    width: float
    arm_px: int
    tint: bool
    hinge_overlap_px: int = 0
    rim_connected: float = 0.
    ear_contact: str = "none"
    ear_gap_px: float | None = None
    temple_detail: np.ndarray | None = None
    panel_visible: bool = False


def _ear_root(view, rot, sign, *, profile=False):
    """Locate the rising edge of the near ear in head-aligned coordinates.

    Face mesh stops at the cheek. Register the upper ear from a strip of
    skin below hair or background, independently of the chosen frame.
    """
    if view.skin is None:
        return None
    p = view.points
    anchor = p[127 if sign < 0 else 356, :2]
    size = distance(p,234,454)
    if size < 80:
        return None
    # In profile, the cheek span shortens while the helix moves farther
    # behind the temple. Search through the crest, past the sideburn.
    extent = .27*size
    rise = .18*size
    if profile:
        span = np.linalg.norm(p[454]-p[234])
        extent = max(.35*size,min(.30*span,.65*size))
        # Yaw compresses the projected cheek width, not the height of the
        # helix. Include its crest so a clipped slope cannot win the search.
        rise = max(rise,min(.18*span,.30*size))
    xs = np.arange(round(.015*size), round(extent))
    ys = np.arange(-round(rise), round(.12*size))
    # Keep the two maps contiguous even for the wider profile search.
    gx = np.float32(anchor[0]+sign*xs*rot[0,0]+ys[:,None]*rot[0,1])
    gy = np.float32(anchor[1]+sign*xs*rot[1,0]+ys[:,None]*rot[1,1])
    skin = cv.remap(view.skin, gx, gy, cv.INTER_LINEAR)
    # Require several adjacent columns and a sustained transition into
    # skin. A single strand of hair or a small highlight is insufficient.
    n = max(3,round(size*.025))
    crossing = (skin[n:-n]>.5) & (skin[:-2*n]<.25) & (skin[2*n:]>.65)
    good = np.flatnonzero(crossing.any(0))
    if len(good)<n:
        return None
    rows = ys[crossing.argmax(0)+n]
    breaks = np.flatnonzero(np.diff(good)>2)+1
    cols = max(np.split(good,breaks),key=len) if len(breaks) else good
    if len(cols)<n:
        return None
    peak = rows[cols].min()
    if peak > .025*size:
        return None
    if profile and peak < -round(.18*size)+n:
        # In the extended strip, require a broad crest that turns back down
        # towards the outer ear. A high straight hairline is not a helix.
        if len(cols)<3*n or np.median(rows[cols[-n:]]) < peak+.5*n:
            return None
    # Aim just inboard of the crest. Let the curved skin boundary, rather
    # than a rectangular texture edge, cut off the temple behind the helix.
    candidates = cols[rows[cols] <= peak + size*.04]
    col = candidates[0]
    row = rows[col]-ys[0]
    return np.float32([gx[row,col],gy[row,col]])


def _hinge(alpha, left):
    """Find a populated row of the outer endpiece, avoiding detached flecks."""
    h,w = alpha.shape
    side = alpha if left else alpha[:,::-1]
    y,x = np.where(side[:,:w//6]>.35)
    valid = (y>=.055*h)&(y<=.60*h)
    if not valid.any():
        return None
    x,y = x[valid],y[valid]
    outer = x <= np.percentile(x,2)+.009*w
    rows = np.unique(y[outer])
    runs = np.split(rows,np.where(np.diff(rows)>2)[0]+1)
    run = max(runs,key=len)
    row = run[len(run)//2]
    col = x[y==row].min()
    return (col if left else w-1-col,row)


def fit(view, frame):
    p = view.points
    iris = (distance(p,469,471)+distance(p,474,476))/2
    eye = distance(p,468,473)
    # Nominal iris diameter 11.7 mm, with an IPD plausibility clamp.
    # The iris occupies only about 20 pixels in the aligned portrait.
    # Give the longer, less quantised inter-pupil baseline more weight.
    px_mm = float(.3*np.clip(iris/11.7, eye/71, eye/56) + .7*eye/63)
    face_mm = distance(p,234,454)/px_mm
    mm = frame.width or face_mm
    return dict(width_mm=round(mm,2), source="catalog" if frame.width else "assumed",
                face_estimate_mm=round(face_mm,2), band=frame.band if frame.width else None,
                catalogue_label=frame.label, label_kind=frame.label_kind,
                temple_length_mm=frame.temple_length_mm,
                ratio=round(mm/face_mm,3), scale=px_mm)


def rim_source(product, opacity):
    """Filter only the hardware in premultiplied space before reduction.

    At the edge of a catalogue cutout, white studio pixels can have a
    nonzero opacity. Use adjacent, covered pixels for their colour. Leave
    highlights within the rim and the separate lens texture intact.
    """
    alpha = np.float32(opacity)
    solid = (alpha > .92).astype(np.uint8)
    edge = (cv.erode(solid,None)==0) & (alpha>0)
    # Restrain decontamination to boundary pixels next to darker hardware.
    inner = cv.erode(product,None)
    bright = cv.cvtColor(product,cv.COLOR_BGR2GRAY)
    darker = cv.cvtColor(inner,cv.COLOR_BGR2GRAY)
    fringe = edge & (bright>155) & (cv.subtract(bright,darker)>45)
    texture = product.copy()
    texture[fringe] = inner[fringe]
    rgba = np.empty((*alpha.shape,4),np.float32)
    rgba[:,:,:3] = texture*alpha[:,:,None]
    rgba[:,:,3] = alpha
    return cv.GaussianBlur(rgba,(3,3),.73)


def _rim_light(composite, rim, portrait):
    """Separate similar tones on the frame and face without a painted outline."""
    # Use the actual displayed background. The same studio highlight can
    # brighten an already dark rim into the surrounding shadow.
    y,x = np.nonzero(rim)
    if not len(x):
        return
    hardware = composite[y,x]
    diff = hardware - portrait[y,x]
    gap = np.max(np.abs(diff),axis=1)
    # A neutral exposure change preserves the differences between colour
    # channels. Taper it over a narrow range and through the existing matte.
    # Specular white and deep black have little headroom in one direction.
    # Roll the highlight or shadow back locally instead of clipping the rim
    # into a similarly bright backdrop or dark lock of hair.
    room = np.minimum(255-hardware.max(axis=1),hardware.min(axis=1))
    strength = 8 + 4*np.maximum(0,1-room/12)
    change = strength * np.square(rim[y,x]*np.maximum(0,1-np.square(gap/32)))
    up = np.minimum(change,255-hardware.max(axis=1))
    down = np.minimum(change,hardware.min(axis=1))
    # Let nearby low-contrast hardware agree on the reflection direction.
    # Keep the local colour difference and available headroom decisive at
    # strong edges. The lens and unrelated portrait pixels never vote.
    delta = .114*diff[:,0]+.587*diff[:,1]+.299*diff[:,2]+.5*(up-down)
    field = np.zeros_like(rim)
    def smooth(values):
        field[y,x] = values
        return cv.GaussianBlur(field,(5,5),1.)[y,x]

    weight = np.maximum(smooth(change),1e-6)
    nearby = smooth(change*np.clip(delta,-3,3))/weight
    # Resolve a patch of 8-bit ties together, so one-level fluctuations
    # cannot print alternating light and dark stripes through a flat rim.
    field[y,x] = np.abs(delta)
    ties = cv.dilate(field,None)[y,x] <= 1
    # Neighbours can break a near-tie, but should never reverse a reliable
    # local reflection and wash a small part of the rim into the portrait.
    lighting = np.where(abs(delta)>1.5,delta,delta+3*nearby)
    direction = np.where(ties | (lighting>=0),np.float32(1),np.float32(-1))
    # Feather the illumination only. The catalogue texture stays sharp.
    vote = smooth(direction*change)/weight
    mix = np.clip(.5 + .375*direction + .125*vote,0,1)
    shift = mix*up - (1-mix)*down
    composite[y,x] = hardware + shift[:,None]


def _seat(p, rot, angle, width, height):
    eyes = p[[468,473],:2].mean(axis=0)
    dx = math.sin(angle)*width*.055
    dy = height*.085
    # Moving pupils are a poor horizontal anchor when the wearer looks
    # sideways. Interpolate the nasal root at the level of the eyes.
    root = .75*p[168,:2]+.25*p[6,:2]
    nasal_x, nasal_y = (root-eyes) @ rot
    if abs(nasal_x)<.16*width and abs(nasal_y)<.10*width:
        dx += .78*np.clip(nasal_x-dx,-.07*width,.07*width)
        # Let the canthi contribute to height without following eyelid or
        # gaze motion. A missing corner cannot move the frame off the eyes.
        eye_line = (p[[33,133,362,263],:2].mean(axis=0)-eyes) @ rot[:,1]
        if abs(eye_line)<.05*width:
            dy += .65*eye_line
    return eyes + rot @ [dx,dy]


def _bridge_base(opacity):
    """Find the underside of the lower coherent bridge, including double bars."""
    h,w = opacity.shape
    half = max(2,round(.01*w))
    c = w//2
    if h<5 or c<=half+1:
        return None
    support = (opacity[:,c-half:c+half]>.5).mean(axis=1)>=.70
    rows = np.flatnonzero(support)
    if not rows.size:
        return None
    end = int(rows[-1])+1
    if end<2 or not .15*h<=end<=.49*h or not support[end-2]:
        return None
    # A tilted product photo can put a lower lens rim across the centre.
    # Require matching underside evidence on both sides of the bridge.
    def bottom(x):
        y = np.flatnonzero(opacity[:,x]>.5)
        return int(y[-1])+1 if len(y) else 0
    left,right = bottom(c-half-1),bottom(c+half+1)
    if (abs(bottom(c)-end)>3 or abs(left-right)>4 or
            min(left,right)<end-4 or max(left,right)>end+10):
        return None
    return (end-.5)/(h-1)


def bridge_fit(front, opacity, measure):
    """One estimate from the front, in frame coordinates shared by all views."""
    if opacity is None:
        return None
    base = _bridge_base(opacity)
    if base is None:
        return None
    p = front.points
    h,w = opacity.shape
    width = measure["width_mm"]*measure["scale"]
    height = width*h/w
    line = p[473,:2]-p[468,:2]
    across = line / max(np.linalg.norm(line),1)
    rot = np.column_stack((across,[-across[1],across[0]]))
    root = .60*p[168,:2]+.40*p[6,:2]
    nasal = (root-p[[468,473],:2].mean(axis=0)) @ rot
    if (not np.isfinite(nasal).all() or abs(nasal[0])>.12*width or abs(nasal[1])>.08*width
            or (p[6,:2]-p[168,:2]) @ rot[:,1] < .015*width):
        return None
    center = _seat(p,rot,math.radians(front.angle),width,height)
    gap = float((root-center) @ rot[:,1] - (base-.5)*height)
    # Leave clearance for the pads and the uncertainty of single-image depth.
    # Cap travel before the upper rim could enter a shallow lens aperture.
    drop = max(0.,min(gap-.008*width,.035*width,.11*height))
    if drop < 1:
        return None
    return dict(underside=base, drop_fraction=drop/width,
                initial_gap_px=round(gap,2), estimated_gap_px=round(gap-drop,2))


def _projection(center,rot,angle,width,height,w,h):
    corners = []
    for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]:
        perspective = 1/(1+x*.13*math.sin(angle))
        corners.append(center+rot @ [width*x*.5*math.cos(angle)*perspective, height*y*.5*perspective])
    source = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    return corners,cv.getPerspectiveTransform(source,np.float32(corners))


def _bridge_move(p, center, rot, width, seat, profile=False):
    root = .60*p[168,:2]+.40*p[6,:2]
    dx = float((root-center) @ rot[:,0])
    shift = np.clip(dx,-.025*width,.025*width) if not profile and abs(dx)<.08*width else 0.
    return np.rint(rot @ [shift,width*seat["drop_fraction"]])


def _far_arm(view, asset, transform, rot, width, left, region, *, profile=False):
    """Show the inner temple only in the gap between far hinge and head."""
    product, opacity, _, arm, _ = asset
    hinge = _hinge(opacity,left)
    if hinge is None:
        return None
    joint = cv.perspectiveTransform(np.float32([[hinge]]),transform)[0,0]
    sign = 1 if left else -1
    # The far ear is hidden. Use the temple landmark only for a bounded
    # inclination, then stop at the first foreground along the return.
    delta = (view.points[127 if left else 356,:2]-joint) @ rot
    slope = np.clip((delta[1]-.035*width)/max(sign*delta[0],.20*width),-.16,.24)
    direction = rot @ [sign,slope]
    reach = width*min(.40 if profile else .24,.72*abs(math.sin(math.radians(view.angle))))
    path = np.rint(joint+np.arange(reach)[:,None]*direction).astype(int)
    x,y = path.T
    if (x<0).any() or (x>=W).any() or (y<0).any() or (y>=H).any():
        return None
    def backdrop(y,x):
        # Use the unadorned studio plate. Keep hair, skin and accessories
        # in front even where segmentation misses a fine edge.
        clear = np.clip((view.image[y,x].min(axis=-1).astype(np.float32)-205)/44,0,1)
        for mask in (view.skin,view.hair):
            if mask is not None:
                clear *= np.clip(1-2*mask[y,x],0,1)
        return clear
    hits = np.flatnonzero(backdrop(y,x)<.25)
    if not len(hits) or hits[0]<3:
        return None
    end = hits[0]
    thick = width*(np.clip(arm.shape[0]/600,.016,.043) if arm is not None else .025)*.78
    low = np.maximum([region[1].start,region[0].start],np.floor(np.minimum(joint,path[end])-thick-1).astype(int))
    high = np.minimum([region[1].stop,region[0].stop],np.ceil(np.maximum(joint,path[end])+thick+2).astype(int))
    if (low>=high).any():
        return None
    iy,ix = np.mgrid[low[1]:high[1],low[0]:high[0]]
    along = sign*((ix-joint[0])*rot[0,0]+(iy-joint[1])*rot[1,0])
    cross = (ix-joint[0])*rot[0,1]+(iy-joint[1])*rot[1,1]-along*slope
    half = thick*(.5-.13*along/reach)
    alpha = np.clip(half+.5-abs(cross),0,1)*backdrop(iy,ix)
    visible = (along>=0)&(along<=end)&(alpha>0)
    if not visible.any():
        return None
    if profile and arm is not None:
        # Use the hardware colour on the inner face, without duplicating
        # the outer logo or sampling white behind a narrow hinge.
        color = np.median(arm.reshape(-1,3),axis=0)
    elif arm is None:
        color = product[hinge[1],hinge[0]]
    else:
        h,w = arm.shape[:2]
        u = (w-1)*(1-along/reach)
        v = (h-1)*(.5+cross/(2*half))
        color = cv.remap(arm,np.float32(u),np.float32(v),cv.INTER_LINEAR,
                         borderMode=cv.BORDER_REPLICATE)[visible]
    return iy[visible],ix[visible],color,.85*alpha[visible,None]


def _sample_profile(layer, matrix, size, *, far=False):
    """Integrate the pixel footprint of a foreshortened catalogue layer."""
    # The opposite rim can shrink to less than 1/8 of the product width.
    # Align area samples about the destination pixel centre, also on rolls.
    sx, sy = (6 if far else 3), 2
    grid = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
    samples = cv.warpPerspective(layer, grid @ matrix, (size[0]*sx, size[1]*sy))
    return cv.resize(samples, size, interpolation=cv.INTER_AREA)


def _tinted_glass(rgb, glass, skin):
    """Replace part of the catalogue's white backing with the wearer's light."""
    if skin is None:
        return .22*rgb + .78*glass
    # One factor for all three channels retains the photographed tint and
    # gradient. Keep 40% of the reflection even over a very dark pupil.
    light = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
    reflection = 1 - .60*skin*(1 - light/255)
    return .22*rgb + (.78*reflection[:,:,None])*glass


def render(view, asset, measure, front, *, prepared=None, inspect_temple=False, panel=None,
           profile=False, accent=None, photographic=False):
    product, opacity, lens, arm, tinted = asset
    if panel is not None:
        arm = panel.arm
    p = view.points
    angle = math.radians(view.angle)
    roll = math.atan2(*(p[473,:2]-p[468,:2])[::-1])
    if profile:
        # One pupil may be hidden. A tiny vertical iris error otherwise
        # tilts the whole frame across a severely foreshortened eye line.
        roll = float(np.clip(roll,-.065,.065))
    rot = np.array([[math.cos(roll),-math.sin(roll)],[math.sin(roll),math.cos(roll)]])
    scale = distance(p,234,454)/max(.7, math.cos(angle))/distance(front.points,234,454)
    # Blend two independent axes to reduce scale jumps on the turns.
    face_height = distance(front.points,10,152)
    if face_height>0:
        height_scale = distance(p,10,152)/face_height
        if .87*scale < height_scale < 1.13*scale:
            scale = .35*scale + .65*height_scale
        if profile:
            # At 60° the cheek span has roughly halved. Recover the depth
            # component instead of reducing the physical product height.
            cheek = np.linalg.norm(p[454]-p[234])/np.linalg.norm(front.points[454]-front.points[234])
            scale = .35*height_scale + .65*np.clip(cheek,.88,1.13)
    width = measure["width_mm"]*measure["scale"]*scale
    h,w = product.shape[:2]
    height = h*width/w
    center = _seat(p,rot,angle,width,height)
    if profile:
        nasal = .8*p[168,:2]+.2*p[6,:2]
        center += rot[:,0]*((nasal-center) @ rot[:,0] - math.sin(angle)*width*.012)
        center -= rot[:,1]*(.045*height)
    corners,transform = _projection(center,rot,angle,width,height,w,h)
    seat = measure.get("bridge_fit")
    if seat:
        # Follow the slope of the nasal ridge when the head turns. Do not
        # move the rim independently of its lenses, shadows or hinge points.
        translation = _bridge_move(p,center,rot,width,seat,profile)
        center += translation
        corners = np.asarray(corners)+translation
        transform[:2] += translation[:,None]*transform[2]

    left = angle>0
    hinge = _hinge(opacity,left) if abs(view.angle)>5 else None
    # Detect the ear in head coordinates only once, independent of any
    # correction to the frame pose.
    target = _ear_root(view,rot,-1 if left else 1,profile=profile) if hinge is not None else None
    far_transform = transform
    if profile:
        # Recede from the centre of the bridge on both sides. Preserve
        # one sampling transform per lens for tint, rim, endpiece and hinge.
        wrap = math.tan(math.radians(8 if tinted else 6))
        def half_plane(side):
            stretch = side*wrap*abs(math.tan(angle))
            affine = np.eye(3)
            affine[:2,:2] += stretch*np.outer(rot[:,0],rot[:,0])
            affine[:2,2] = center-affine[:2,:2] @ center
            return affine @ transform
        far_transform, transform = half_plane(-1),half_plane(1)
        # Reconstruct the front seat without rendering another portrait.
        from .profile_fit import eye_shift, hinge_rotation
        fp = front.points
        line = fp[473,:2]-fp[468,:2]
        across = line / max(np.linalg.norm(line),1)
        fr = np.column_stack((across,[-across[1],across[0]]))
        fa = math.radians(front.angle)
        fw = measure["width_mm"]*measure["scale"]
        fc = _seat(fp,fr,fa,fw,fw*h/w)
        if seat:
            fc += _bridge_move(fp,fc,fr,fw,seat)
        _,frontal = _projection(fc,fr,fa,fw,fw*h/w,w,h)
        base = seat["underside"] if seat else _bridge_base(opacity)
        move = eye_shift(view,front,lens,opacity,transform,frontal,width,
                         far=far_transform,underside=base)
        center += move
        for plane in (transform,far_transform):
            plane[:2] += move[:,None]*plane[2]
        if target is not None:
            change = hinge_rotation(view,center,rot,width,lens,opacity,transform,far_transform,
                                    hinge,_hinge(opacity,not left),target,base)
            if change is not None:
                transform,far_transform = change @ transform,change @ far_transform
                # Split the two planes along their common projected bridge.
                # Its normal also defines transverse arm and occlusion distances.
                down = change[:2,:2] @ rot[:,1]
                down /= np.linalg.norm(down)
                rot = np.column_stack(([down[1],-down[0]],down))
                center = change[:2,:2] @ center+change[:2,2]
        source = np.float32([[[0,0],[w-1,0],[w-1,h-1],[0,h-1]]])
        corners = cv.perspectiveTransform(source,transform)[0]

    # Limit resampling to the projected accessory. Independent interpolation
    # of straight RGB and opacity used to put a white line below dark rims.
    x0,y0 = np.maximum(0,np.floor(np.min(corners,axis=0)).astype(int)-2)
    x1,y1 = np.minimum([W,H],np.ceil(np.max(corners,axis=0)).astype(int)+3)
    region = np.s_[y0:y1,x0:x1]
    local = np.array([[1,0,-x0],[0,1,-y0],[0,0,1]]) @ transform
    size = (int(x1-x0),int(y1-y0))
    if prepared is None:
        prepared = rim_source(product,opacity)
    if profile:
        near = 1 if angle>0 else -1
        gy,gx = np.mgrid[y0:y1,x0:x1]
        lateral = (gx-center[0])*rot[0,0]+(gy-center[1])*rot[1,0]
        other = near*lateral>0
        far_local = np.array([[1,0,-x0],[0,1,-y0],[0,0,1]]) @ far_transform
    def project_layer(layer):
        if not profile:
            return cv.warpPerspective(layer,local,size)
        result = _sample_profile(layer,local,size)
        result[other] = _sample_profile(layer,far_local,size,far=True)[other]
        return result
    rgba = project_layer(prepared)
    a = np.zeros((H,W),np.float32)
    a[region] = rgba[:,:,3]
    tex = np.zeros((H,W,3),np.uint8)
    tex[region] = np.clip(np.rint(rgba[:,:,:3]/np.maximum(rgba[:,:,3:],1e-6)),0,255).astype(np.uint8)
    lens_area = np.zeros_like(a)
    if tinted and profile:
        # Keep the studio backdrop out of the semi-transparent edge, just
        # as for the rim. Integrate transmission and colour together.
        filtered = project_layer(np.dstack((product*lens[:,:,None],lens)))
        lens_area[region] = filtered[:,:,3]
        glass = np.zeros_like(tex)
        glass[region] = np.clip(np.rint(filtered[:,:,:3] /
            np.maximum(filtered[:,:,3:],1e-6)),0,255).astype(np.uint8)
    else:
        lens_area[region] = project_layer(lens)
    if profile and view.skin is not None:
        # The nasal ridge occludes the far lens below the saddle.
        below = np.clip((gy-p[6,1])/5.,0,1)
        ridge = np.clip((near*lateral-.01*width)/3.,0,1)*below
        visibility = 1-ridge*np.clip(view.skin[region]*1.2,0,1)
        a[region] *= visibility
        lens_area[region] *= visibility
    if tinted and not profile:
        glass = np.zeros_like(tex)
        glass[region] = cv.warpPerspective(product,local,size,borderMode=cv.BORDER_REPLICATE)
    # Near hinge follows the temple, which recedes behind the ear.
    arm_mask = np.zeros((H,W),np.uint8)
    arm_rgb = np.zeros_like(tex)
    arm_transform = None
    contact, gap = "none", None
    if hinge is not None:
        joint = cv.perspectiveTransform(np.float32([[hinge]]),transform)[0,0]
        sign = -1 if left else 1
        reach = 0 if target is None else sign*((target-joint) @ rot[:,0])
        if target is None or reach<.05*width:
            target = None
            ear = p[127 if left else 356,:2]
            reach = sign*((ear-joint) @ rot[:,0])+.078*width
        if reach>2:
            thick = max(3,width*(np.clip(arm.shape[0]/600,.016,.043) if arm is not None else .025))
            # The catalogue arm is sampled from a 160 px high side view.
            # A perforated panel has its own scale and texture coordinates.
            traced = panel is None and arm is not None and hasattr(accent, "taper")
            strip = (profile or traced) and panel is None and arm is not None
            broad = traced and accent.broad
            if strip:
                ceiling = .078 if broad else .05
                thick = max(3,np.clip(arm.shape[0]*height/160,.016*width,ceiling*width))
                if traced and not left:
                    accent = accent.oriented()
            # Extend *along* the arm under the hinge so even steep angles
            # cross the actual projected joint. Follow the head's roll.
            if target is not None:
                slope = ((target-joint) @ rot[:,1])/reach
                contact = "ear"
            else:
                slope = np.clip(((ear-joint) @ rot[:,1] - .035*width)/reach,-.12,.26)
                contact = "estimated"
            limit = math.inf
            if profile and measure.get("temple_length_mm"):
                # The catalogue includes the bent tip behind the ear. Its
                # straight projection is an upper bound, not a target. Only
                # depth foreshortens with yaw, the vertical rise does not.
                length = measure["temple_length_mm"]*measure["scale"]*scale
                sine = abs(math.sin(angle))
                limit = length*sine/math.hypot(1,slope*sine)
                if reach > limit:
                    reach, target, contact = limit, None, "estimated"
            if target is not None:
                root_distance = reach
                reach = min(limit,reach+.055*width)
            direction = rot @ [sign,slope]
            # The outer strip starts at the hinge itself. Only the small
            # overlap needed to close the joint should hide behind the rim.
            overlap = min(.55*thick, max(2., .18*thick)) if traced else .55*thick
            start = joint-direction*overlap
            ear = joint+direction*reach
            normal = rot[:,1]*thick
            tip = .5 if traced else .33
            pts = np.float32([start-normal*.5, ear-normal*tip,
                              ear+normal*tip, start+normal*.5])
            if traced:
                from .arm_shape import shape_arm
                # Same perspective scale as the rim (0.13 per half width).
                recession = min(.15, .26*reach/(width*abs(math.tan(angle))))
                arm, accent = shape_arm(arm_mask,start,ear,normal,accent,recession)
            else:
                cv.fillConvexPoly(arm_mask,np.rint(pts*16).astype(np.int32),255,cv.LINE_AA,shift=4)
            if arm is not None:
                ah,aw = arm.shape[:2]
                if strip and not traced:
                    # Compensate for both foreshortening and the extra
                    # horizontal stretch that taper gives the printed logo.
                    v,u = np.indices((ah,aw),dtype=np.float32)
                    from .temple import arm_u
                    u = arm_u(u,aw)
                    arm = cv.remap(arm,u,v,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
                mat = cv.getPerspectiveTransform(np.float32([[aw-1,0],[0,0],[0,ah-1],[aw-1,ah-1]]),pts)
                if strip:
                    arm_transform = mat
                # Only sample a projected strip inside the arm's bounds.
                # Keep the original transform for the full-resolution inlay.
                x,y,ww,hh = cv.boundingRect(arm_mask) if profile or traced else (0,0,W,H)
                local = np.array([[1,0,-x],[0,1,-y],[0,0,1]]) @ mat if profile or traced else mat
                if ww and hh:
                    cv.warpPerspective(cv.GaussianBlur(arm,(3,3),.75),local,(ww,hh),
                                       dst=arm_rgb[y:y+hh,x:x+ww],borderMode=cv.BORDER_REPLICATE)
            else:
                arm_rgb[:] = np.median(product[opacity>.75],axis=0)
            iy,ix = np.nonzero(arm_mask)
            along = sign*((ix-joint[0])*rot[0,0]+(iy-joint[1])*rot[1,0])
            if target is not None:
                # Short hair behind the temple remains behind it. Only
                # skin belonging to the upper ear can occlude this end.
                offset = along - root_distance
                occluder = np.clip((view.skin[iy,ix]-.2)*1.8,0,1)
                # In profile we see skin along much of the temple. Start
                # tucking the arm behind the ear at the measured root,
                # within one antialiasing ramp of the crest.
                lead = min(3., .04*width) if profile else .04*width
                fade = 1-occluder*np.clip((offset+lead)/3,0,1)
                # A narrow ear may have hair again just beyond the helix.
                # Never let the hidden tip emerge on its other side.
                fade *= np.clip((max(3,.52*thick)-offset)/3,0,1)
                if broad:
                    # Curve the cut along the ear instead of terminating a
                    # thick bar with a vertical edge over the helix.
                    cross = (ix-joint[0])*rot[0,1]+(iy-joint[1])*rot[1,1]-along*slope
                    fade *= np.clip((3-offset-.48*cross)/4,0,1)
            else:
                fade = np.clip((reach-along)/max(3,reach*.12),0,1)
                if view.hair is not None:
                    hair = view.hair[iy,ix]
                    # With no visible helix, tuck the arm into the first
                    # sustained foreground hair after the endpiece.
                    covered = (hair>.65)&(along>thick)
                    if covered.sum()>thick*2:
                        contact = "hair"
                        start_hide = np.percentile(along[covered],5)
                        cross = (ix-joint[0])*rot[0,1]+(iy-joint[1])*rot[1,1]-along*slope
                        # The foreground lock cuts diagonally across the
                        # temple. Once covered, the tip stays behind it.
                        fade *= np.clip((start_hide+thick-.6*cross-along)/max(6,thick),0,1)
            arm_mask[iy,ix] = np.rint(arm_mask[iy,ix]*fade).astype(np.uint8)
            if target is not None:
                # The skin mask can drop out again above a narrow helix.
                # Discard detached tips before casting shadows or measuring
                # contact. Preserve the antialiased edge of the hinge strip.
                box = arm_mask[iy.min():iy.max()+1,ix.min():ix.max()+1]
                count, labels = cv.connectedComponents((box>=90).astype(np.uint8))
                if count > 2:
                    first = np.argmin(np.where(arm_mask[iy,ix]>=90,along,np.inf))
                    strip_id = labels[iy[first]-iy.min(),ix[first]-ix.min()]
                    keep = cv.dilate((labels==strip_id).astype(np.uint8),np.ones((3,3),np.uint8))
                    box[keep==0] = 0
                visible = arm_mask[iy,ix]>=90
                gap = round(float(np.hypot(ix[visible]-target[0],iy[visible]-target[1]).min(initial=width)),2)
    # Limit the floating-point blend to the accessory and a shadow margin.
    bounds = cv.boundingRect(((a>0)|(lens_area>0)|(arm_mask>0)).astype(np.uint8))
    x,y,ww,hh = bounds
    region = np.s_[max(y-22,0):min(H,y+hh+22),max(x-22,0):min(W,x+ww+22)]
    image = view.image.copy()
    rim = a[region]
    lens = lens_area[region][:,:,None]
    color = tex[region]
    extent = (rim.shape[1],rim.shape[0])
    shadow_src = np.maximum(rim,arm_mask[region]/np.float32(300))
    shadow = cv.GaussianBlur(cv.warpAffine(shadow_src,np.float32([[1,0,1],[0,1,5]]),extent),(0,0),3.2)
    # A second, much shorter shadow grounds the bridge at the nose. Avoid
    # casting a dark halo onto the studio backdrop beyond a turned cheek.
    if view.skin is not None:
        skin = np.clip(view.skin[region],0,1)
        shadow *= .25+.75*skin
        yy,xx = np.ogrid[region[0].start:region[0].stop,region[1].start:region[1].stop]
        across = ((xx-center[0])*rot[0,0]+(yy-center[1])*rot[1,0])/width
        contact_mask = np.clip((.165-np.abs(across))/.07,0,1)*skin
        tight = cv.GaussianBlur(cv.warpAffine(rim,np.float32([[1,0,0],[0,1,2]]),extent),(0,0),1.25)
        shadow += .85*tight*contact_mask
    rgb = image[region].astype(np.float32)*(1-.27*shadow[:,:,None])
    b = arm_mask[region][:,:,None]/np.float32(255)
    rgb += (arm_rgb[region]-rgb)*b
    support = np.zeros((H,W),bool)
    if abs(view.angle)>=10:
        far = _far_arm(view,asset,far_transform,rot,width,not left,region,profile=profile)
        if far is not None:
            iy,ix,inner,fade = far
            loc = iy-region[0].start,ix-region[1].start
            rgb[loc] += (inner-rgb[loc])*fade
            support[iy,ix] = True
    if tinted:
        if photographic:
            from .portrait_finish import transmission
            tint = transmission(rgb, glass[region], skin if view.skin is not None else None)
        else:
            tint = _tinted_glass(rgb, glass[region], skin if view.skin is not None else None)
        rgb += (tint-rgb)*lens
    else:
        # Clear glass transmits the eye's natural contrast. Keep a faint
        # highlight along the upper lens instead of a uniform white veil.
        rows = np.arange(region[0].start,region[0].stop)
        glint = np.exp(-((rows-center[1]+.30*height)/(.105*height))**2)
        rgb += (255-rgb)*(.018*lens*glint[:,None,None])
    # Extrude a narrow rim on turned heads before laying the original colours back.
    offset = int(round(math.sin(angle)*5))
    edge = rim
    if profile and offset:
        # A single displaced copy leaves a bright slit between two outlines
        # on foreshortened rims. Fill the depth continuously, back to front.
        depth = max(1,round(abs(math.sin(angle))*width*(.009 if tinted else .014)))
        for k in range(depth,0,-1):
            shift = np.float32([[1,0,-math.copysign(k,angle)],[0,1,0]])
            layer = cv.warpAffine(rim,shift,extent,flags=cv.INTER_NEAREST)
            edge = np.maximum(edge,layer)
            shade = .86-.19*k/depth
            rgb += (shade*cv.warpAffine(color,shift,extent,flags=cv.INTER_NEAREST)-rgb)*layer[:,:,None]
    elif offset:
        shift = np.float32([[1,0,-offset],[0,1,0]])
        edge = cv.warpAffine(rim,shift,extent,flags=cv.INTER_NEAREST)
        rgb += (.68*cv.warpAffine(color,shift,extent,flags=cv.INTER_NEAREST)-rgb)*edge[:,:,None]
    rgb += (color-rgb)*rim[:,:,None]
    _rim_light(rgb,rim,image[region])
    image[region] = np.clip(np.rint(rgb),0,255).astype(np.uint8)
    support[region] |= (shadow>0)|(b[:,:,0]>0)|(lens[:,:,0]>0)|(rim>0)|(edge>0)
    overlap = int(np.count_nonzero((arm_mask>=90)&(a>=.35)))
    # A rimless tinted lens is the structure linking bridge to hinge. Test
    # its actual transmitted area as well as the visible metal hardware.
    joined = (a>=.25)
    if tinted:
        joined |= lens_area>.45
    areas = cv.connectedComponentsWithStats(joined.astype(np.uint8))[2][1:,cv.CC_STAT_AREA]
    continuity = float(areas.max(initial=0)/max(1,areas.sum()))
    detail, visible = None, False
    if inspect_temple and abs(view.angle)>=10:
        from .temple import place_panel, detail_crop
        layer = place_panel(panel,opacity,transform,angle,left,height,hinge) if panel is not None else None
        detail, visible = detail_crop(image,arm_mask,a,lens_area,layer,support,
                                      accent=accent,arm_transform=arm_transform)
    return Render(image,a,tex,support,lens_area,
                  width*math.cos(angle),int(np.count_nonzero(arm_mask)),tinted,overlap,continuity,
                  contact,gap,detail,visible)
