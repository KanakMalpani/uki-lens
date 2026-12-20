"""Seat a foreshortened frame using the open lens around the visible eye."""
import math

import cv2 as cv
import numpy as np


# Contours run from the temporal corner around the lower and upper lids.
_LIDS = (
    [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246],
    [263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466],
)


def _visible_eye(view, width):
    side = 0 if view.angle>0 else 1
    iris = 468 if side==0 else 473
    pupil = view.points[iris,:2]
    lid = view.points[_LIDS[side],:2]
    if (not np.isfinite(pupil).all() or not np.isfinite(lid).all()
            or np.max(np.linalg.norm(lid-pupil,axis=1))>.24*width):
        return None
    return iris,pupil,lid


def _clearance(mask):
    """Signed distance to the inner rim, negative outside the lens."""
    distance = cv.distanceTransform(mask.astype('uint8'),cv.DIST_L2,5)
    distance -= cv.distanceTransform((~mask).astype('uint8'),cv.DIST_L2,5)
    return distance


def hinge_rotation(view, center, rot, width, lens, opacity, near, far,
                   hinge, opposite, ear, underside):
    """Return a bounded rigid rotation about the saddle, or keep the eye fit.

    Measure the line between *projected* hinge centres. Perspective and wrap
    mean its angle differs from both the source x axis and the iris line.
    The far pupil is often hidden at this yaw. A visible ear provides an
    independent constraint on the near end of the frame.
    """
    if ear is None or hinge is None or opposite is None or width <= 0:
        return None
    def project(point, matrix):
        return cv.perspectiveTransform(np.float32([[point]]),matrix)[0,0]

    joint = project(hinge,near)
    other = project(opposite,far)
    axis = joint-other
    span = np.linalg.norm(axis)
    if span < .22*width:
        return None
    axis = axis/span
    normal = np.array([-axis[1],axis[0]])
    arm = ear-joint
    reach = arm @ axis
    if not .18*width < reach < .95*width:
        return None
    bend = math.atan2(arm @ normal,reach)
    # Leave small, natural differences in perspective alone. A very steep
    # return is more likely to be a hair or segmentation boundary.
    if not math.radians(4) < abs(bend) < math.radians(25):
        return None
    h,w = opacity.shape
    pivot = center if underside is None else project(((w-1)*.5,underside*(h-1)),near)
    # A head roll rotates the image. A frame tilted *on* the face rotates
    # before yaw foreshortens it. Solve both about the same saddle and keep
    # the simpler head roll unless the projected hinge line improves.
    def rotations(compression):
        scale = np.array([compression,1.])
        across = axis/scale
        across /= np.linalg.norm(across)
        down = np.array([-across[1],across[0]])
        ray = (ear-pivot)/scale
        offset = ((joint-pivot)/scale) @ down
        length = np.linalg.norm(ray)
        if ray @ across <= 0 or abs(offset) >= length:
            return
        turn = math.atan2(ray @ down,ray @ across) - math.asin(offset/length)
        roll = math.atan2(rot[1,0]*compression,rot[0,0])
        limit = math.radians(5.5)
        turn = float(np.clip(np.clip(roll+turn,-limit,limit)-roll,-limit,limit))
        if not math.isfinite(turn) or turn*bend <= 0:
            return
        fractions = (1.,.5) if compression == 1 else (1.,.75,.5,.25)
        for fraction in fractions:
            c,s = math.cos(turn*fraction),math.sin(turn*fraction)
            # S R S^-1 is rigid in the unforeshortened frame plane.
            yield np.array([[c,-s*compression],[s/compression,c]])
    # Verify pupil and eyelid clearance in the current near-lens opening.
    # Inverse-rotate the landmarks, not the pixels of the fitted product.
    eye = _visible_eye(view,width)
    if eye is None:
        return None
    _,pupil,lid = eye
    opening = _opening(lens,opacity,near,pupil,round(.53*width))
    if opening is None:
        return None
    _,aperture,mask,origin = opening
    distance = _clearance(mask)
    points = np.vstack((pupil,lid))
    def room(points):
        return cv.remap(distance,np.float32(points-origin)[None],None,cv.INTER_LINEAR)[0]
    minimum = np.minimum(room(points),.012*width)
    best = None
    error = abs(bend)
    cosine = math.cos(math.radians(view.angle))
    for compression in (1.,cosine):
        if compression != 1 and (not .35 < cosine < .75 or span > .75*width or error < math.radians(2)):
            break
        for rotation in rotations(compression):
            # The two maps have unit determinant. Transform the landmarks
            # back through the same map that will be applied to both rims.
            sample = (points-pivot) @ np.linalg.inv(rotation).T+pivot
            if (np.any(abs(sample[0]-pupil) > .065*aperture)
                    or np.any(room(sample)<minimum)):
                continue
            line = rotation @ axis
            remaining = ear-pivot-rotation @ (joint-pivot)
            residual = abs(math.atan2(line[0]*remaining[1]-line[1]*remaining[0],line @ remaining))
            if residual < error:
                best = rotation
                error = residual
            break
    if best is None:
        return None
    change = np.eye(3)
    change[:2,:2] = best
    change[:2,2] = pivot-best @ pivot
    return change


def _opening(lens, opacity, transform, pupil, radius):
    """Measure the two chords through the pupil, stopping at the first rim."""
    origin = np.rint(pupil).astype(int)-radius
    local = np.array([[1,0,-origin[0]],[0,1,-origin[1]],[0,0,1]]) @ transform
    size = (2*radius+1,)*2
    mask = ((cv.warpPerspective(lens,local,size)>.45) &
            (cv.warpPerspective(opacity,local,size)<.35))
    if not mask[radius,radius]:
        return None
    edges = []
    for line in (mask[radius],mask[:,radius]):
        closed = np.flatnonzero(~line)
        if not closed.size or closed[0]>=radius or closed[-1]<=radius:
            return None
        edges.append((closed[closed<radius][-1]+.5,closed[closed>radius][0]-.5))
    start,end = np.array(edges).T
    span = end-start
    if span.min()<12:
        return None
    return (pupil-origin-start)/span,span,mask,origin


def _nose_gap(view, opacity, far, underside, width, move):
    """Measure exposed backdrop between nasal silhouette and far inner rim."""
    h,w = opacity.shape
    source = np.float32([[[(w-1)*.5,underside*(h-1)]]])
    saddle = cv.perspectiveTransform(source,far)[0,0]
    x,y = np.rint(saddle+move).astype(int)
    sign = 1 if view.angle>0 else -1
    rows = np.arange(y+3,y+round(.40*width*h/w))
    t = np.arange(-round(.06*width),round(.12*width))
    xs = x+sign*t
    if (len(rows)<5 or rows[0]<0 or rows[-1]>=view.skin.shape[0] or
            xs.min()<0 or xs.max()>=view.skin.shape[1]):
        return 0
    region = (rows[:,None],xs)
    sky = (view.image[region].min(-1)>225) & (view.skin[region]<.35)
    edge = np.where(sky[:,:-1]&sky[:,1:],t[:-1],np.inf).min(axis=1)
    # Project just the strip under the saddle. Measure the first actual
    # metal edge, ignoring an absent inner rim or an isolated bright pixel.
    local = np.array([[sign,0,sign*(move[0]-xs[0])],
                      [0,1,move[1]-rows[0]],[0,0,1]]) @ far
    rim = cv.warpPerspective(opacity,local,(len(t),len(rows)))
    metal = np.where((rim>.35)&(t>1),t,width).min(axis=1)
    gaps = np.where(metal<.116*width,np.maximum(0,metal-edge),0)
    if np.count_nonzero(gaps)<5:
        return 0
    return min(round(.02*width),int(np.ceil(np.percentile(gaps,95))))


def eye_shift(view, front, lens, opacity, transform, frontal, width, *, far=None, underside=None):
    """Keep the pupil near its frontal seat without sacrificing lid clearance.

    Search only whole-pixel translations near the nasal saddle. Score against
    the true opening, including non-rectangular rims. Neither lens can move
    independently and an unreliable contour leaves the nasal fit in place.
    """
    eye = _visible_eye(view,width)
    if eye is None:
        return np.zeros(2)
    iris,pupil,lid = eye
    radius = round(.53*width)
    ref = _opening(lens,opacity,frontal,front.points[iris,:2],radius)
    near = _opening(lens,opacity,transform,pupil,radius)
    if ref is None or near is None:
        return np.zeros(2)
    uv,span,mask,origin = near
    # A little room for eye-to-lens depth and gaze changes on a turn.
    target = np.clip(ref[0],[.36,.35],[.64,.45])
    slack = np.array([.02,.015])
    delta = uv-target
    desired = (delta-np.clip(delta,-slack,slack))*span
    limit = max(1,round(.018*width))
    offsets = np.arange(-limit,limit+1)
    moves = np.stack(np.meshgrid(offsets,offsets),axis=-1).reshape(-1,2)
    distance = _clearance(mask)
    sample = np.float32(lid-origin-moves[:,None,:])
    clearance = cv.remap(distance,sample,None,cv.INTER_LINEAR).min(axis=1)
    cost = np.square(moves-desired).sum(axis=1)
    cost += 8*np.maximum(0,.017*width-clearance)**2
    # Never trade a previously unobstructed eyelid for better centring.
    cost[clearance<min(.012*width,clearance[len(moves)//2])] = np.inf
    best = cost.argmin()
    move = moves[best]
    if far is None or underside is None or view.skin is None:
        return move
    gap = _nose_gap(view,opacity,far,underside,width,move)
    required = gap
    # A narrow opening can still graze the outer corner at the ordinary
    # travel limit. Only use the extra inward range if it clears that lid.
    if clearance[best]<.012*width:
        gap = max(gap,round(.015*width))
    if gap:
        candidates = np.tile(move,(gap+1,1))
        candidates[:,0] -= (1 if view.angle>0 else -1)*np.arange(gap+1)
        samples = np.float32(lid-origin-candidates[:,None,:])
        room = cv.remap(distance,samples,None,cv.INTER_LINEAR).min(axis=1)
        safe = (room>=min(room[0],.017*width)) & (abs(candidates[:,0])<=round(.032*width))
        # Once the gap is closed, stop as soon as the lid is clear.
        enough = safe & (np.arange(gap+1)>=required) & (room>=.012*width)
        chosen = np.flatnonzero(enough)[0] if enough.any() else np.flatnonzero(safe)[-1]
        move = candidates[chosen]
    return move
