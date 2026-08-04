"""
collapse_lars_labels.py

Converts LaRS (COCO panoptic format) into the same single-class ("Class 0:
Obstacle") YOLO dataset as USVTrack, so both merge into unified_maritime/.

KEY DECISION — keep only the 8 DYNAMIC "thing" classes, drop all "stuff":
    keep : 11 Boat/ship, 12 Row boats, 13 Paddle board, 14 Buoy,
           15 Swimmer, 16 Animal, 17 Float, 19 Other
    drop : 1 Static Obstacle (shoreline/piers — a full-frame box!),
           3 Water, 5 Sky
Static Obstacle is an amorphous "stuff" region; its bbox spans most of the
frame, so boxing it would poison detection. It's handled by segmentation in
LaRS's world, not detection — which is not our task.

Each segment already carries a COCO bbox [x, y, w, h] in pixels (top-left
origin), same convention as USVTrack gt.txt — so no mask decoding is needed.
Image width/height vary per image and are looked up per image_id.

Output (mirrors the USVTrack converter):
    <out>/images/<split>/lars_<stem>.jpg
    <out>/labels/<split>/lars_<stem>.txt   # every line: "0 xc yc w h"
"""

import argparse
import json
import shutil
from pathlib import Path

# The 8 dynamic obstacle "thing" categories. Everything else is dropped.
THING_IDS = {11, 12, 13, 14, 15, 16, 17, 19}


def convert(ann_path: Path, img_src: Path, out_img: Path, out_lbl: Path, no_background: bool):
    data = json.loads(ann_path.read_text())

    # image_id -> (width, height, file_name)
    img_meta = {im["id"]: (im["width"], im["height"], im["file_name"])
                for im in data["images"]}

    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    # LaRS images may sit flat OR nested in per-scene subfolders, while the JSON
    # only gives a bare file_name. Build a {file_name -> full path} index once by
    # walking img_src recursively, then look each image up in it. Robust to any
    # nesting. (If two files share a name across scenes, last one wins -- warn.)
    index = {}
    for p in img_src.rglob("*.jpg"):
        if p.name in index:
            print(f"  [warn] duplicate filename across folders: {p.name}")
        index[p.name] = p
    print(f"  indexed {len(index)} images under {img_src}")

    written, backgrounds, kept_boxes, dropped_stuff, missing = 0, 0, 0, 0, 0

    for ann in data["annotations"]:
        W, H, file_name = img_meta[ann["image_id"]]
        lines = []
        for seg in ann["segments_info"]:
            if seg["category_id"] not in THING_IDS:
                dropped_stuff += 1
                continue
            x, y, w, h = seg["bbox"]                 # COCO pixel [x,y,w,h]
            xc = (x + w / 2.0) / W
            yc = (y + h / 2.0) / H
            nw, nh = w / W, h / H
            # clamp defensively
            xc, yc = min(max(xc, 0.0), 1.0), min(max(yc, 0.0), 1.0)
            nw, nh = min(max(nw, 0.0), 1.0), min(max(nh, 0.0), 1.0)
            if nw <= 0 or nh <= 0:
                continue
            lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

        if not lines and no_background:
            continue
        if not lines:
            backgrounds += 1
        kept_boxes += len(lines)

        stem = Path(file_name).stem
        src_img = index.get(file_name)
        if src_img is None:
            missing += 1
            continue

        shutil.copy2(src_img, out_img / f"lars_{stem}.jpg")
        (out_lbl / f"lars_{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else "")
        )
        written += 1

    print(f"  {written} frames written ({backgrounds} background), "
          f"{kept_boxes} obstacle boxes kept, {dropped_stuff} stuff/other segments dropped, "
          f"{missing} images missing")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lars-root", default="datasets/lars")
    ap.add_argument("--out-root", default="datasets/unified_maritime")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--no-background", action="store_true",
                    help="skip frames with no dynamic obstacle (default keeps them)")
    args = ap.parse_args()

    lars = Path(args.lars_root)
    for split in args.splits:
        # annotation file lives at panoptic_annotations.json/<split>/panoptic_<split>.json
        ann_path = lars / "panoptic_annotations.json" / split / f"panoptic_{split}.json"
        img_src = lars / "images" / split
        if not ann_path.exists():
            print(f"[skip] no annotation file at {ann_path}")
            continue
        if not img_src.is_dir():
            print(f"[skip] no image dir at {img_src}")
            continue

        print(f"[{split}] {ann_path.name} + {img_src}")
        convert(
            ann_path, img_src,
            Path(args.out_root) / "images" / split,
            Path(args.out_root) / "labels" / split,
            args.no_background,
        )


if __name__ == "__main__":
    main()