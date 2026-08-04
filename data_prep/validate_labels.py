"""
validate_labels.py — draw converted YOLO labels back onto their images so you
can confirm, by eye, that boxes land on real obstacles. Uses Pillow only.
    pip install pillow
"""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


def draw_one(img_path: Path, lbl_path: Path, out_path: Path):
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)
    for line in lbl_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        cls, xc, yc, w, h = line.split()
        xc, yc, w, h = float(xc), float(yc), float(w), float(h)
        x1 = (xc - w / 2) * W
        y1 = (yc - h / 2) * H
        x2 = (xc + w / 2) * W
        y2 = (yc + h / 2) * H
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        draw.text((x1, max(0, y1 - 12)), f"cls {cls}", fill=(255, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/unified_maritime")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="", help="only sample labels starting with this (e.g. lars_ or usv_)")
    args = ap.parse_args()

    root = Path(args.root)
    img_dir = root / "images" / args.split
    lbl_dir = root / "labels" / args.split
    out_dir = root / "viz" / args.split

    non_empty = [p for p in lbl_dir.glob(f"{args.prefix}*.txt") if p.stat().st_size > 0]
    if not non_empty:
        print(f"No non-empty labels matching '{args.prefix}*' in {lbl_dir}")
        return

    random.seed(args.seed)
    picks = random.sample(non_empty, min(args.n, len(non_empty)))
    print(f"Rendering {len(picks)} frames -> {out_dir}")
    for lbl_path in picks:
        matches = list(img_dir.glob(lbl_path.stem + ".*"))
        if not matches:
            print(f"  [miss] no image for {lbl_path.name}")
            continue
        draw_one(matches[0], lbl_path, out_dir / (lbl_path.stem + ".jpg"))
        print(f"  {lbl_path.stem}: {len(lbl_path.read_text().splitlines())} box(es)")
    print(f"\nOpen {out_dir} and confirm every red box sits on a vessel/obstacle.")


if __name__ == "__main__":
    main()