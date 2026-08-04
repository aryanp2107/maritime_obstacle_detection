"""
carve_usv_val.py

The unified val split is currently LaRS-only, so validation says nothing about
USVTrack (open-water / marine-motion) performance. This holds out a few WHOLE
USVTrack sequences from train -> val so evaluation covers both datasets.

USVTrack frames are named  usv_s<seq>_<frame>.jpg  (LaRS are lars_*), so we
group by the s<seq> token and move complete groups.
"""

import argparse
import re
import shutil
from collections import defaultdict
from pathlib import Path

SEQ_RE = re.compile(r"^usv_s([^_]+)_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/unified_maritime")
    ap.add_argument("--n", type=int, default=5, help="how many USVTrack sequences to hold out")
    ap.add_argument("--dry-run", action="store_true", help="show the plan, move nothing")
    args = ap.parse_args()

    root = Path(args.root)
    tr_img, tr_lbl = root / "images" / "train", root / "labels" / "train"
    va_img, va_lbl = root / "images" / "val", root / "labels" / "val"
    va_img.mkdir(parents=True, exist_ok=True)
    va_lbl.mkdir(parents=True, exist_ok=True)

    # group USVTrack train images by sequence id
    seqs = defaultdict(list)
    for img in tr_img.glob("usv_s*_*.jpg"):
        m = SEQ_RE.match(img.name)
        if m:
            seqs[m.group(1)].append(img)

    seq_ids = sorted(seqs.keys(), key=lambda s: (len(s), s))  # natural-ish sort
    if not seq_ids:
        print("No USVTrack (usv_s*) frames found in train — nothing to carve.")
        return
    if args.n >= len(seq_ids):
        print(f"n={args.n} >= {len(seq_ids)} sequences available; refusing to empty train.")
        return

    # even spacing across the sorted list
    step = len(seq_ids) / args.n
    picked = [seq_ids[int(i * step)] for i in range(args.n)]

    print(f"{len(seq_ids)} USVTrack sequences in train; holding out {len(picked)}: {picked}")

    moved_imgs = 0
    for sid in picked:
        frames = seqs[sid]
        print(f"  seq {sid}: {len(frames)} frames -> val")
        if args.dry_run:
            continue
        for img in frames:
            lbl = tr_lbl / (img.stem + ".txt")
            shutil.move(str(img), str(va_img / img.name))
            if lbl.exists():
                shutil.move(str(lbl), str(va_lbl / lbl.name))
            moved_imgs += 1

    if args.dry_run:
        print("\n[dry-run] nothing moved. Re-run without --dry-run to apply.")
    else:
        print(f"\nMoved {moved_imgs} images (+labels) to val. "
              f"val now contains LaRS + {len(picked)} USVTrack sequences.")


if __name__ == "__main__":
    main()