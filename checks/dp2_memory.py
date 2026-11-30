"""Where Depth Pro 2's memory goes on a 16-frame window at 1920x1080 (Spring's size): allocated memory at
each block of the encoder and before decoding. Prints one line per block."""

import sys

import cv2
import torch

from depthbench import data
from depthbench.adapters import adapter_class

opts = dict(a.split("=") for a in sys.argv[1:])
a = adapter_class("dp2-l")(**{k: int(v) for k, v in opts.items()})
a.load()
G = 2**30
print(f"after load: {torch.cuda.memory_allocated() / G:.2f} GB")
enc = a.model.encoder
for i, b in enumerate(enc.blocks):
    b.register_forward_pre_hook(lambda m, args, i=i: print(
        f"block {i:2d} in: alloc {torch.cuda.memory_allocated() / G:.2f} GB, peak {torch.cuda.max_memory_allocated() / G:.2f} GB, "
        f"x {tuple(args[0].shape)} {args[0].dtype}", flush=True))
frames = [cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_CUBIC) for f in data.sequences("wreck")[1].frames(0, 16)]
torch.cuda.reset_peak_memory_stats()
try:
    out = a.predict(frames, "frames-16")
    print(f"done: peak {torch.cuda.max_memory_allocated() / G:.2f} GB")
except torch.OutOfMemoryError:
    print(f"OOM: alloc {torch.cuda.memory_allocated() / G:.2f} GB, peak {torch.cuda.max_memory_allocated() / G:.2f} GB")
    print(torch.cuda.memory_summary(abbreviated=True)[:3000])
