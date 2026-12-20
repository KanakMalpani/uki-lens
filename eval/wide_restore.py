"""Local supervised deblurring of real portrait crops; no identity synthesis."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .paired_decoder import check_pairs
from .portrait_variant import _digest


def model():
    layers = [nn.Conv2d(1, 24, 3, padding=1), nn.LeakyReLU(.1)]
    for _ in range(4):
        layers.extend([nn.Conv2d(24, 24, 3, padding=1), nn.LeakyReLU(.1)])
    layers.append(nn.Conv2d(24, 1, 3, padding=1))
    return nn.Sequential(*layers)


def patches(folder, rows, split):
    """Take intact skin/eye, mouth and jaw crops only from the requested split."""
    taken, crops, used = set(), [], []
    for r in rows:
        if r["split"] != split:
            continue
        with np.load(folder/(r["id"]+".npz"), allow_pickle=False) as data:
            for key in ("side", "front"):
                digest = r[key+"_hash"]
                if digest in taken or (key=="side" and r.get("side_height", 999)<175):
                    continue
                taken.add(digest)
                gray = cv.cvtColor(data[key], cv.COLOR_BGR2GRAY)
                pts = data[key+"_points"][:,:2]
                positive = r[key+"_yaw"] > 0
                eye = pts[[33,133] if positive else [263,362]].mean(0)
                cheek = pts[205 if positive else 425]
                jaw = pts[172 if positive else 397]
                mouth = pts[[13,14,61 if positive else 291]].mean(0)
                centres = [eye, eye+[0,-22], cheek, .6*jaw+.4*cheek,
                           mouth, .65*pts[152]+.35*mouth, pts[1]]
                for centre in centres:
                    x,y = np.rint(centre).astype(int)
                    crop = gray[y-36:y+36, x-36:x+36]
                    if crop.shape != (72,72) or (crop > 249).mean()>.06 or crop.std()<6:
                        continue
                    # Exclude already soft targets and nearly flat areas.
                    energy = cv.Laplacian(cv.GaussianBlur(crop, (3,3), .52),cv.CV_32F).std()
                    if energy < 2.7:
                        continue
                    crops.append(crop.copy())
                    used.append((r["id"], key))
                    if key=="side" and 55<=abs(r["side_yaw"])<=65 and split=="train":
                        crops.extend([crop.copy(),crop.copy()])
    if len(crops)<8:
        raise ValueError("Too few sharp source patches")
    return torch.from_numpy(np.stack(crops)).float()[:,None]/255., used


def filter_kernel(sigma, device):
    x = torch.arange(-7, 8, device=device, dtype=torch.float32)
    g = torch.softmax(-.5*(x/sigma).square(),dim=0)
    return (g[:,None]*g[None,:])[None,None]


def degrade(clean, sigma, noise):
    softened = F.conv2d(clean, filter_kernel(sigma,clean.device), padding=7)
    return softened + noise*torch.randn_like(clean)


def band(t):
    return t - F.avg_pool2d(t, 9, 1, 4, count_include_pad=False)


def predict(net, blurred):
    # A zero-mean residual avoids learning a brightness/skin-tone transform.
    return band(net(band(blurred)*12.))/12.


def centre(t):
    return t[...,10:-10,10:-10]


@torch.no_grad()
def score(net, clean):
    # A fixed blur on unseen people, scored against unmodified real patches.
    total, n = torch.zeros(2, device=clean.device), 0
    for part in clean.split(32):
        for sigma in (1., 1.75, 2.25):
            blur = F.conv2d(part, filter_kernel(sigma,part.device), padding=7)
            pred = blur + predict(net, blur)
            total += torch.stack([centre(t-part).abs().mean() for t in (blur,pred)])*len(part)
            n += len(part)
    return (total * (255/n)).tolist()


def train(folder, out, steps=550, cpu=False):
    torch.manual_seed(3858)
    torch.set_num_threads(4)
    rng = np.random.default_rng(3858)
    device = "cuda" if torch.cuda.is_available() and not cpu else "cpu"
    rows = json.loads((folder/"pairs.json").read_text())
    check_pairs(rows)
    out.mkdir(exist_ok=False)
    inputs, used = patches(folder, rows, "train")
    inputs = inputs.to(device)
    validation = patches(folder, rows, "validation")[0].to(device)
    net = model().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00018)
    best, logs = float("inf"), []
    path = out/"restore.pth"
    print("patches",len(inputs),"device",device, flush=True)
    for step in range(1, steps+1):
        target = inputs[torch.randint(len(inputs),(24,),device=device)]
        if rng.random()<.5:
            target = target.flip(3)
        # Train against several widths, including near-sharp inputs to bound ringing.
        sigma = rng.uniform(.35,.7) if rng.random()<.15 else rng.uniform(.85,2.55)
        blurred = degrade(target, sigma, rng.uniform(.0,.003))
        restored = blurred + predict(net, blurred)
        err = centre(restored-target)
        loss = err.abs().mean() + .22*(err.diff(dim=-1).abs().mean()+err.diff(dim=-2).abs().mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.2)
        optimizer.step()
        schedule.step()
        if step%110==0 or step==steps:
            initial, final = score(net, validation)
            logs.append([step,initial,final])
            print("validation",logs[-1],flush=True)
            if final < best:
                best = final
                torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},path)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
    test, _ = patches(folder, rows, "test")
    result = dict(validation=logs, test_mae=score(net, test.to(device)), test_patches=len(test),
                  train_patches=len(used), distinct_training_pairs=len({k for k,_ in used}),
                  high_yaw_training_targets=len({k for k,t in used if t=="side"
                       and any(r["id"]==k and 55<=abs(r["side_yaw"])<=65 for r in rows)}),
                  seed=3858, weights_sha256=_digest(path), pairs_sha256=_digest(folder/"pairs.json"))
    (out/"manifest.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result,flush=True)


def load(folder, device):
    path = folder/"restore.pth"
    meta = json.loads((folder/"manifest.json").read_text())
    if meta["weights_sha256"] != _digest(path):
        raise ValueError("Unexpected restoration checkpoint")
    net = model()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return net.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def restore(net, view, amount=1.):
    """Limit deblur to the interior of the face and keep colours and anchors."""
    if not 0<=amount<=1.5:
        raise ValueError("Invalid restoration strength")
    if not amount or view.skin is None or view.hair is None or len(view.points)<468:
        return view
    points = view.points[:468,:2]
    if not np.isfinite(points).all():
        return view
    height,width = view.image.shape[:2]
    x,y = np.maximum(0,np.floor(points.min(0)).astype(int)-22)
    x1,y1 = np.minimum([width,height],np.ceil(points.max(0)).astype(int)+22)
    if min(y1-y,x1-x)<90:
        return view
    region = np.s_[y:y1, x:x1]
    image = view.image[region]
    gray = cv.cvtColor(image,cv.COLOR_BGR2GRAY).astype(np.float32)
    hull = np.zeros_like(gray)
    cv.fillConvexPoly(hull,cv.convexHull(np.rint(points-[x,y]).astype(np.int32)),1.)
    support = hull*np.clip((view.skin[region]-.3)*2.,0.,1.)*(1.-view.hair[region])
    weight = np.minimum(support,cv.GaussianBlur(cv.erode(support,np.ones((7,7),np.uint8)), (0,0),4))
    if weight.max()<.1:
        return view
    device = next(net.parameters()).device
    raw = torch.from_numpy(gray).to(device)/255.
    residual = predict(net,raw[None,None])[0,0].cpu().numpy()*255.
    # Suppress sensor noise and prevent undershoot or overshoot on strong edges.
    fine = gray-cv.GaussianBlur(gray,(0,0),.75)
    mid = gray-cv.GaussianBlur(gray,(0,0),2.2)
    noise = cv.boxFilter(fine*fine,-1,(11,11))
    energy = cv.boxFilter(mid*mid,-1,(11,11))
    gain = np.clip((energy - 2.5*noise)/(energy+2.),0.,1.)
    correction = np.clip(residual*amount,-17.,17.) * weight * gain
    correction -= cv.GaussianBlur(correction,(0,0),6) * weight
    b,g,r = cv.split(image)
    lo = -cv.min(cv.min(b,g),r).astype(np.float32)
    hi = 255 - cv.max(cv.max(b,g),r)
    change = np.clip(np.rint(np.clip(correction,-17.,17.)*support),lo,hi)
    result = view.image.copy()
    result[region] = image + change[...,None]
    return replace(view,image=result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--steps",type=int,default=550)
    parser.add_argument("--cpu",action="store_true")
    args = parser.parse_args()
    train(args.data,args.output,args.steps,args.cpu)
