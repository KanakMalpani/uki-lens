"""Private synthetic timing only. No mounted datasets, credentials, or images."""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

torch.manual_seed(0)
np.random.seed(0)
gpu = torch.cuda.get_device_name()
driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).decode().splitlines()[0]
trace = Path("trace.jsonl")


def record(variant, start, **fields):
    row = dict(variant=variant, gpu=gpu, driver=driver, cuda=torch.version.cuda,
               torch=torch.__version__, wall_seconds=time.perf_counter()-start, **fields)
    print(row, flush=True)
    with trace.open("a") as stream:
        print(json.dumps(row), file=stream)


face = np.full((512, 512, 3), 248, np.uint8)
cv2.ellipse(face, (256, 255), (134, 183), 0, 0, 360, (210, 162, 126), -1)
alpha = np.zeros((512, 512), np.float32)
for x in (192, 320):
    cv2.circle(face, (x, 230), 10, (35, 30, 22), -1)
    cv2.ellipse(alpha, (x, 235), (58, 40), 0, 0, 360, 1, 6)
cv2.ellipse(face, (256, 315), (42, 18), 0, 10, 170, (110, 55, 48), 4)
for i in range(11):
    start = time.perf_counter()
    shadow = cv2.GaussianBlur(np.roll(alpha, 5, 0), (0, 0), 4)
    out = face * (1 - .3 * shadow[:, :, None]) * (1 - alpha[:, :, None])
    record("B5-shadow-microbenchmark", start, seed=i, opencv=cv2.__version__)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers==0.37.1",
                       "transformers==4.57.6", "accelerate==1.12.0", "sentencepiece==0.2.1"])
from diffusers import Flux2KleinPipeline

model = "black-forest-labs/FLUX.2-klein-4B"
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
pipe = Flux2KleinPipeline.from_pretrained(model, torch_dtype=dtype)
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()
for i, pose in enumerate(["front", "front", "turned right 30 degrees", "turned left 30 degrees"]):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    pipe(image=Image.fromarray(face), prompt=f"Studio headshot of this person, {pose}, dark shirt, white background, no eyewear.",
         num_inference_steps=4, guidance_scale=1., width=768, height=1024,
         generator=torch.Generator("cpu").manual_seed(max(0, i-1)))
    torch.cuda.synchronize()
    record("B3", start, model=model, pose=pose, warmup=i==0, precision=str(dtype),
           peak_vram_gb=torch.cuda.max_memory_allocated()/1e9, seed=max(0, i-1), steps=4)
