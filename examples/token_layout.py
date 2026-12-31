import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inputs"))
from focus_avit.quadtree import compile_focus_quadtree, compile_full_16px_boxes
from focus_avit.planner_bridge import grow_bool


def make_frames():
    side = 720
    active = np.ones((45, 45), dtype=bool)
    dense = compile_full_16px_boxes(active).tolist()
    frames = []
    previous = None
    for i in range(12):
        objects = [[100 + 16*i, 170 + 4*i, 88, 112],
                   [470 - 9*i, 405 - 7*i, 96, 80]]
        mask = torch.zeros((side, side), dtype=torch.bool)
        for x, y, w, h in objects:
            mask[y:y+h, x:x+w] = True
        prior = mask if previous is None else previous
        high = grow_bool(F.avg_pool2d(prior.float()[None, None], 16)[0, 0] >= .01, 1)
        boxes = compile_focus_quadtree(high.long()*2, high.long()*4, active, side, b_max=256)
        coverage = np.zeros_like(active, dtype=np.int32)
        for x, y, size in boxes:
            coverage[y//16:(y+size)//16, x//16:(x+size)//16] += 1
        assert np.all(coverage == 1) and len(boxes) <= 256
        frames.append({"objects": objects, "mask": boxes.tolist()})
        previous = mask
    return {"side": side, "dense": dense, "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = make_frames()
    (args.output / "planner-demo.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    frame = data["frames"][5]
    image = Image.new("RGB", (720, 720), "#e9edf1")
    draw = ImageDraw.Draw(image)
    for xywh, color in zip(frame["objects"], ("#cf7758", "#5884b8")):
        x,y,w,h = xywh
        draw.rounded_rectangle((x,y,x+w,y+h), radius=18, fill=color)
    for x,y,size in frame["mask"]:
        draw.rectangle((x,y,min(x+size,719),min(y+size,719)), outline="#233d61", width=1)
    image.save(args.output / "synthetic_demo.png")
    print(f"Generated {len(data['frames'])} frames; dense: {len(data['dense'])} tokens")


if __name__ == "__main__":
    main()
