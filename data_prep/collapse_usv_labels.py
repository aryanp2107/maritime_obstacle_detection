"""
collapse_usv_labels.py

Converts USVTrack (MOT-format) sequences into a single-class ("Class 0: Obstacle")
YOLO dataset, walking image + label together so nothing can desync.

SOURCE OF TRUTH: each sequence's gt/gt.txt (pixel coords, guaranteed frame<->image
pairing), NOT the pre-flattened raw_yolo_labels/ (which risks orphaned labels).

gt.txt columns (per your seqinfo):
    frame_id, object_id, bb_left, bb_top, bb_width, bb_height, active, class_id, visibility

Output layout (YOLO-ready, image tree mirrored by label tree):
    <out>/images/<split>/usv_s<seq>_<frame>.jpg
    <out>/labels/<split>/usv_s<seq>_<frame>.txt   # every line: "0 xc yc w h"
"""

import argparse
import configparser
import shutil
from collections import defaultdict
from pathlib import Path


def read_seqinfo(seq_dir: Path):
    """Read imWidth/imHeight/imDir/imExt/name from seqinfo.ini (per-sequence).

    Fails loudly (naming the sequence) rather than letting a missing file or a
    blank/zero dimension slide through and blow up later as a divide-by-zero.
    configparser.read() silently ignores an unreadable path, so we check first.
    """
    ini = seq_dir / "seqinfo.ini"
    if not ini.exists():
        raise FileNotFoundError(f"[{seq_dir.name}] no seqinfo.ini at {ini}")

    cfg = configparser.ConfigParser()
    cfg.read(ini)
    if "Sequence" not in cfg:
        raise ValueError(f"[{seq_dir.name}] seqinfo.ini has no [Sequence] section")
    s = cfg["Sequence"]

    def dim(key):
        raw = (s.get(key) or "").strip()
        if not raw or not raw.isdigit() or int(raw) <= 0:
            raise ValueError(f"[{seq_dir.name}] bad {key}={raw!r} in seqinfo.ini")
        return int(raw)

    return {
        "name": s.get("name", seq_dir.name),
        "im_dir": s.get("imDir", "img1"),
        "im_ext": s.get("imExt", ".jpg"),
        "width": dim("imWidth"),
        "height": dim("imHeight"),
    }


def parse_gt(gt_path: Path, width: int, height: int, keep_inactive: bool, min_vis: float):
    """
    Group gt.txt into {frame_id: [ (xc, yc, w, h) normalized ]}.
    Applies active-flag and visibility filters; clamps boxes to [0, 1].
    """
    by_frame = defaultdict(list)
    dropped = 0
    if not gt_path.exists():
        return by_frame, dropped

    for line in gt_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        frame_id = int(float(parts[0]))
        bb_left, bb_top, bb_w, bb_h = map(float, parts[2:6])
        active = int(float(parts[6])) if len(parts) > 6 else 1
        vis = float(parts[8]) if len(parts) > 8 else 1.0

        if (not keep_inactive and active != 1) or vis < min_vis:
            dropped += 1
            continue

        # pixel (top-left, w, h) -> normalized YOLO (center, w, h)
        xc = (bb_left + bb_w / 2.0) / width
        yc = (bb_top + bb_h / 2.0) / height
        nw = bb_w / width
        nh = bb_h / height

        # clamp (a few GT boxes run past the frame edge)
        xc, yc = min(max(xc, 0.0), 1.0), min(max(yc, 0.0), 1.0)
        nw, nh = min(max(nw, 0.0), 1.0), min(max(nh, 0.0), 1.0)
        if nw <= 0 or nh <= 0:
            dropped += 1
            continue

        by_frame[frame_id].append((xc, yc, nw, nh))
    return by_frame, dropped


def process_sequence(seq_dir, split, out_img, out_lbl, args):
    info = read_seqinfo(seq_dir)
    img_dir = seq_dir / info["im_dir"]
    boxes, dropped = parse_gt(
        seq_dir / "gt" / "gt.txt", info["width"], info["height"],
        args.keep_inactive, args.min_visibility,
    )

    # Images are timestamp-named (e.g. 1665134065.06432.jpg), but gt.txt refers to frame IDs.
    all_frames = sorted(img_dir.glob(f"*{info['im_ext']}"))

    written, backgrounds = 0, 0
    for idx, img_path in enumerate(all_frames):
        frame_id = idx + 1                     # 1-based to match gt.txt
        if (frame_id - 1) % args.stride != 0:  # stride over frame index, not list slice
            continue
        objs = boxes.get(frame_id, [])
        if not objs and args.no_background:
            continue
        if not objs:
            backgrounds += 1

        stem = f"usv_s{info['name']}_{frame_id:06d}"
        shutil.copy2(img_path, out_img / f"{stem}{info['im_ext']}")
        (out_lbl / f"{stem}.txt").write_text(
            "".join(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n" for xc, yc, w, h in objs)
        )
        written += 1

    print(f"  seq {info['name']:>4} [{split}]: {written} frames "
          f"({backgrounds} background, {dropped} boxes filtered)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usv-root", default="datasets/usvtrack/images",
                    help="folder containing train/ val/ test/")
    ap.add_argument("--out-root", default="datasets/unified_maritime")
    ap.add_argument("--splits", nargs="+", default=["train", "val"],
                    help="test usually has no gt.txt; excluded by default")
    ap.add_argument("--stride", type=int, default=1,
                    help="keep every Nth frame (raise to thin ~25fps near-duplicates)")
    ap.add_argument("--min-visibility", type=float, default=0.0)
    ap.add_argument("--keep-inactive", action="store_true",
                    help="keep boxes with active flag != 1 (default drops them)")
    ap.add_argument("--no-background", action="store_true",
                    help="skip frames with zero boxes (default keeps them as negatives)")
    args = ap.parse_args()

    usv_root = Path(args.usv_root)
    for split in args.splits:
        split_dir = usv_root / split
        if not split_dir.is_dir():
            print(f"[skip] no '{split}' split at {split_dir}")
            continue
        out_img = Path(args.out_root) / "images" / split
        out_lbl = Path(args.out_root) / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        seqs = sorted(d for d in split_dir.iterdir() if d.is_dir())
        print(f"[{split}] {len(seqs)} sequences -> {out_img}")
        for seq_dir in seqs:
            if not (seq_dir / "gt" / "gt.txt").exists():
                print(f"  seq {seq_dir.name}: no gt.txt, skipped")
                continue
            process_sequence(seq_dir, split, out_img, out_lbl, args)


if __name__ == "__main__":
    main()