"""Sample material colours of the real EASE apartment from photos (ResearchSpace/studios/vrb-artifact/media, read in
place) for cram/appearance.py: mean colour of a box per material, raw sRGB, plus a try at exposing each photo on its
white wall (assumed albedo 0.80 linear). The try fails (mixed daylight and ceiling light, walls in shade read 0.43-0.72),
so appearance.py takes hue and relative lightness from the raw values and the albedos stay ILLUSTRATIVE.
Writes data/apartment_colours.json and data/apartment_colours_*.png (the boxes drawn on the photos).

    python3 -I scripts/sample_apartment_colours.py
"""
import json, sys, os
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent / "data"
import numpy as np
from PIL import Image, ImageDraw
M = os.path.expanduser("~/ResearchSpace/studios/vrb-artifact/media/")
SHOTS = {
 "apartment-lab-1.jpg": {"_wall": (60, 120, 190, 520), "wall_1": (60, 120, 190, 520), "front_anthracite": (660, 110, 820, 340), "front_anthracite_2": (870, 110, 1090, 220),
                         "worktop_oak": (1135, 665, 1225, 700), "hob": (620, 790, 760, 860), "island_edge_oak": (420, 880, 700, 990)},
 "apartment-lab-2.jpg": {"floor": (120, 850, 1400, 990), "sofa_velvet": (480, 500, 590, 590), "sofa_back": (900, 400, 1080, 450), "coffee_top_oak": (1000, 540, 1150, 590), "wall_2": (100, 150, 280, 350), "armchair_velvet": (90, 650, 300, 760),
                         "coffee_table_oak": (640, 640, 790, 760)},
 "apartment-lab-3.jpg": {"_wall": (1420, 300, 1470, 600), "wall_3": (1420, 300, 1470, 600), "wardrobe_oak": (1200, 330, 1380, 690), "floor_2": (780, 760, 1120, 960)},
}
lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
srgb = lambda l: np.where(l <= 0.0031308, l * 12.92, 1.055 * np.clip(l, 0, None) ** (1 / 2.4) - 0.055)
out, sheet = {}, []
for f, boxes in SHOTS.items():
    im = Image.open(M + f).convert("RGB"); a = np.asarray(im) / 255.0
    wall = boxes.get("_wall")
    if wall:
        w = lin(a[wall[1]:wall[3], wall[0]:wall[2]].reshape(-1, 3)).mean(0)
        gain = 0.80 / w                       # per channel: white balance + exposure
    else:
        gain = None
    d = im.copy(); dr = ImageDraw.Draw(d)
    for k, (x0, y0, x1, y1) in boxes.items():
        dr.rectangle((x0, y0, x1, y1), outline=(255, 0, 0), width=4); dr.text((x0 + 4, y0 + 4), k, fill=(255, 0, 0))
        if k.startswith("_"): continue
        px = lin(a[y0:y1, x0:x1].reshape(-1, 3))
        out[k] = dict(photo=f, box=[x0, y0, x1, y1], raw_srgb=srgb(px.mean(0)).round(3).tolist(),
                      gain=None if gain is None else gain.round(3).tolist())
        if gain is not None:
            out[k]["albedo_srgb"] = srgb(np.clip(px.mean(0) * gain, 0, 1)).round(3).tolist()
            out[k]["spread"] = srgb(np.clip(np.percentile(px, [10, 90], axis=0) * gain, 0, 1)).round(3).tolist()
    d.thumbnail((900, 900)); d.save(OUT / ("apartment_colours_" + f.replace(".jpg", ".png")))
json.dump(out, open(OUT / "apartment_colours.json", "w"), indent=1)
for k, v in out.items(): print(f"{k:20s} raw {v['raw_srgb']}  albedo {v.get('albedo_srgb')}")
