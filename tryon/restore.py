"""Recover visible eyes behind a removable frame, strictly inside its mask."""
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

EYES = ((33,160,159,158,133,153,145,144),(362,385,386,387,263,373,374,380))


def disk(radius):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)


def frame_mask(accessory, points):
    """Require a single frame spanning the nose and two uncovered eyes."""
    if not np.isfinite(accessory).all() or not np.isfinite(points).all():
        return None
    eye = points[[468,473],:2].mean(axis=0)
    pd = float(np.linalg.norm(points[468,:2]-points[473,:2]))
    if not 80 <= pd <= 160 or accessory.shape != (640,640):
        return None
    yy,xx = np.ogrid[:640,:640]
    x,y = (xx-eye[0])/pd,(yy-eye[1])/pd
    band = (y>-.31)&(y<1.05)&(abs(x)<1.42)
    binary = ((accessory>.115)&band).astype('uint8')
    n,labels,_,_ = cv.connectedComponentsWithStats(binary)
    central = (abs(x)<.35)&(y>-.28)&(y<.65)
    label = int(np.argmax(np.bincount(labels[central & (binary>0)],minlength=n)))
    if not label:
        return None
    mask = (labels==label).astype(np.uint8)
    for sign in (-1,1):
        if np.count_nonzero((sign*x>.55)&(mask>0)) < .045*pd*pd:
            return None
    eyes = np.zeros_like(mask)
    for eyepts in EYES:
        area = np.zeros_like(mask)
        contour = cv.convexHull(points[list(eyepts),:2].round().astype(np.int32))
        cv.fillConvexPoly(area,contour,1)
        if area.sum()<.016*pd*pd or (accessory[area>0]>.35).mean()>.13:
            return None
        eyes |= area
    low = np.median(np.where(mask)[0])>eye[1]+pd*.21
    if low:
        contours,_ = cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(mask,contours,-1,1,-1)
    mask = cv.dilate(mask,disk(round(.043*pd)))
    mask[cv.dilate(eyes,disk(1))>0] = 0
    # Deep or oversized lenses can cover too much of the nose and cheeks.
    if mask.sum() > (1.35 if low else 1.8)*pd*pd:
        return None
    if mask[:, :64].any() or mask[:,576:].any():
        return None
    return mask


class FrameCleaner:
    """Use only a local, digest-verified TorchScript model. No portrait cache."""
    def __init__(self, path: Path, device):
        self.device = device
        self.model = torch.jit.load(str(path),map_location="cpu").eval().to(device)

    @torch.inference_mode()
    def apply(self, image, mask):
        # Fixed 512px square around the eye line. Copy back *only* the
        # detected accessory and its narrow interpolation margin.
        roi = np.s_[32:544,64:576]
        patch = image[roi]
        rgb = torch.from_numpy(patch[:,:,::-1].copy()).permute(2,0,1).float().to(self.device)[None]/255.
        area = torch.from_numpy(mask[roi]).float().to(self.device)[None,None]
        result = self.model(rgb,area)
        pixels = (result[0].clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()[:,:,::-1]
        out = image.copy()
        out[roi] = np.where(mask[roi][:,:,None]>0,pixels,patch)
        return out

    def warmup(self):
        if self.device=="cuda":
            mask = np.zeros((640,640),np.uint8)
            mask[250:270,290:340] = 1
            for _ in range(2):
                self.apply(np.full((640,640,3),128,np.uint8),mask)
