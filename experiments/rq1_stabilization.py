"""
RQ1 Synthetic Perturbation Harness -- ALL SEQUENCES
Maritime Obstacle Detection & Horizon Stabilization

Extends the single-sequence harness to run across EVERY USVTrack val sequence,
so RQ1 is confirmed as a finding (consistent across scenes) rather than a single
data point. Same design as before:

  * perturb with the TRUE time-correlated pitch/roll angle,
  * correct with a NOISY estimate (bias + noise + latency),
  * baseline = UNSTAB (perturbed) vs STAB (perturbed+corrected), CLEAN = ceiling,
  * GT transformed by the SAME homography applied to the pixels in each condition,
  * detector (best.onnx) FROZEN throughout.

Per sequence it reports P/R/F1/mIoU + a temporal-consistency proxy, and a verdict:
  BIT  = did the perturbation actually degrade detection? (CLEAN->UNSTAB drop)
  HELP = did stabilization recover recall?               (UNSTAB->STAB gain)
RQ1 holds cleanly only where BIT is true AND HELP is positive.
"""

import cv2, glob, math, random
import numpy as np
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

#  CONFIG 
CFG = {
    "model":      "/content/drive/MyDrive/maritime_runs/baseline_yolov8n/weights/best.onnx",
    "img_dir":    "/content/unified_maritime/images/val",
    "lbl_dir":    "/content/unified_maritime/labels/val",
    "max_frames_per_seq": None,   # None = all frames; set an int for a quick pass

    "fps":        5.0,

    "hfov_deg":   80.0,

    # validated "motion actually bites" amplitudes from the s32 run
    "roll_amp_deg":  30.0, "roll_freq_hz":  0.25,
    "pitch_amp_deg": 15.0, "pitch_freq_hz": 0.15,

    # noisy IMU estimate fed to the corrector only
    "est_bias_deg":   0.5,
    "est_noise_deg":  1.0,
    "est_latency_fr": 1,

    "conf":       0.25,
    "iou_match":  0.50,
    "device":     "cpu",         
    "seed":       0,

    # thresholds for the per-sequence verdict
    "bit_thresh":  0.05,          # CLEAN->UNSTAB recall drop must exceed this to "bite"
    "help_thresh": 0.02,          # UNSTAB->STAB recall gain to count as "help"

    "save_viz":   True,
    "viz_out":    "/content/rq1_viz",
    "viz_seq_only_first": True,   
}

# repo config integration: override paths from configs/config.py when present 
try:
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.append(str(_P(__file__).resolve().parents[1]))
    from configs import config as _C
    CFG["model"]   = _C.WEIGHTS_ONNX
    CFG["img_dir"] = _C.VAL_IMG_DIR
    CFG["lbl_dir"] = _C.VAL_LBL_DIR
    CFG["device"]  = _C.DEVICE
except Exception:
    pass  


#  GEOMETRY 
def build_K(w, h, hfov_deg):
    f = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]], dtype=np.float64)

def R_pitch_roll(pitch_deg, roll_deg):
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx

def perturb_H(pitch, roll, K, Kinv):
    return K @ R_pitch_roll(pitch, roll) @ Kinv

def correct_H(pitch_est, roll_est, K, Kinv):
    return K @ R_pitch_roll(pitch_est, roll_est).T @ Kinv

def warp(img, H):
    h, w = img.shape[:2]
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


# BOXES 
def yolo_to_xyxy(lines, w, h):
    out = []
    for ln in lines:
        p = ln.split()
        if len(p) < 5:
            continue
        cx, cy, bw, bh = float(p[1]) * w, float(p[2]) * h, float(p[3]) * w, float(p[4]) * h
        out.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
    return np.array(out, dtype=np.float64).reshape(-1, 4)

def transform_boxes(boxes, H, w, h):
    out = []
    for x1, y1, x2, y2 in boxes:
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64).reshape(-1, 1, 2)
        tp = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        nx1, nx2 = np.clip([tp[:, 0].min(), tp[:, 0].max()], 0, w)
        ny1, ny2 = np.clip([tp[:, 1].min(), tp[:, 1].max()], 0, h)
        if nx2 - nx1 > 2 and ny2 - ny1 > 2:
            out.append([nx1, ny1, nx2, ny2])
    return np.array(out, dtype=np.float64).reshape(-1, 4)

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def score_frame(dets, gts, thr):
    matched, tp, ious = set(), 0, []
    for d in dets:
        best, best_iou = -1, thr
        for gi, g in enumerate(gts):
            if gi in matched:
                continue
            i = iou(d, g)
            if i >= best_iou:
                best, best_iou = gi, i
        if best >= 0:
            matched.add(best); tp += 1; ious.append(best_iou)
    return tp, len(dets) - tp, len(gts) - tp, ious


# MOTION
def true_angle(idx, c):
    t = idx / c["fps"]
    roll  = c["roll_amp_deg"]  * math.sin(2 * math.pi * c["roll_freq_hz"]  * t)
    pitch = c["pitch_amp_deg"] * math.sin(2 * math.pi * c["pitch_freq_hz"] * t + 1.0)
    return pitch, roll

def est_angle(idx, c):
    src = max(0, idx - c["est_latency_fr"])
    p, r = true_angle(src, c)
    p += np.random.normal(c["est_bias_deg"], c["est_noise_deg"])
    r += np.random.normal(c["est_bias_deg"], c["est_noise_deg"])
    return p, r


#  DISCOVER 
def discover_sequences(c):
    imgs = sorted(glob.glob(f'{c["img_dir"]}/*.jpg'))
    usv = [p for p in imgs if Path(p).stem.startswith("usv_s")]
    seqs = defaultdict(list)
    for p in usv:
        prefix = "_".join(Path(p).stem.split("_")[:2]) + "_"   # usv_s32_
        seqs[prefix].append(p)
    for k in seqs:
        seqs[k] = sorted(seqs[k])
        if c["max_frames_per_seq"]:
            seqs[k] = seqs[k][:c["max_frames_per_seq"]]
    return dict(sorted(seqs.items()))


def draw(img, gts, dets):
    v = img.copy()
    for x1, y1, x2, y2 in gts:
        cv2.rectangle(v, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    for x1, y1, x2, y2 in dets:
        cv2.rectangle(v, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    return v


# PER-SEQUENCE RUN 
def run_sequence(c, model, K, Kinv, frames, save_viz=False):
    conds = ["CLEAN", "UNSTAB", "STAB"]
    agg = {x: {"tp": 0, "fp": 0, "fn": 0, "iou": [], "rec": []} for x in conds}

    def detect(im):
        r = model.predict(im, conf=c["conf"], imgsz=640, verbose=False, device=c["device"])[0]
        return r.boxes.xyxy.cpu().numpy()

    def tally(name, dets, gts):
        tp, fp, fn, ious = score_frame(dets, gts, c["iou_match"])
        a = agg[name]; a["tp"] += tp; a["fp"] += fp; a["fn"] += fn; a["iou"] += ious
        if len(gts) > 0:
            a["rec"].append(tp / (tp + fn))

    im0 = cv2.imread(frames[0]); H_img, W_img = im0.shape[:2]
    for i, fpath in enumerate(frames):
        img = cv2.imread(fpath)
        lp = Path(f'{c["lbl_dir"]}/{Path(fpath).stem}.txt')
        gt0 = yolo_to_xyxy(lp.read_text().splitlines() if lp.exists() else [], W_img, H_img)

        tally("CLEAN", detect(img), gt0)

        p_t, r_t = true_angle(i, c)
        Hp = perturb_H(p_t, r_t, K, Kinv)
        pert = warp(img, Hp)
        gt_p = transform_boxes(gt0, Hp, W_img, H_img)
        du = detect(pert); tally("UNSTAB", du, gt_p)

        p_e, r_e = est_angle(i, c)
        Hc = correct_H(p_e, r_e, K, Kinv)
        stab = warp(pert, Hc)
        gt_s = transform_boxes(gt0, Hc @ Hp, W_img, H_img)
        ds = detect(stab); tally("STAB", ds, gt_s)

        if save_viz and i < 6:
            Path(c["viz_out"]).mkdir(parents=True, exist_ok=True)
            row = cv2.hconcat([draw(img, gt0, detect(img)), draw(pert, gt_p, du), draw(stab, gt_s, ds)])
            cv2.imwrite(f'{c["viz_out"]}/cmp_{i:03d}.jpg', row)
    return agg


def summarize(a):
    tp, fp, fn = a["tp"], a["fp"], a["fn"]
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    F1 = 2 * P * R / max(1e-9, P + R)
    mIoU = float(np.mean(a["iou"])) if a["iou"] else 0.0
    rec = np.array(a["rec"]) if a["rec"] else np.array([0.0])
    return dict(P=P, R=R, F1=F1, mIoU=mIoU, rmu=rec.mean(), rsd=rec.std())


#  RUN ALL 
def run_all(cfg=CFG):
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    model = YOLO(cfg["model"], task="detect")
    seqs = discover_sequences(cfg)
    print(f"Found {len(seqs)} USVTrack val sequences: {list(seqs.keys())}\n")

    im0 = cv2.imread(next(iter(seqs.values()))[0]); H_img, W_img = im0.shape[:2]
    K = build_K(W_img, H_img, cfg["hfov_deg"]); Kinv = np.linalg.inv(K)

    pooled = {x: {"tp": 0, "fp": 0, "fn": 0, "iou": [], "rec": []} for x in ["CLEAN", "UNSTAB", "STAB"]}
    print(f'{"sequence":<12}{"frames":>7}{"CLEAN_R":>9}{"UNSTAB_R":>10}{"STAB_R":>8}'
          f'{"bit":>7}{"help":>7}  verdict')
    print("-" * 78)

    per_seq = {}
    for si, (prefix, frames) in enumerate(seqs.items()):
        viz = cfg["save_viz"] and (si == 0 or not cfg["viz_seq_only_first"])
        agg = run_sequence(cfg, model, K, Kinv, frames, save_viz=viz)
        s = {k: summarize(v) for k, v in agg.items()}
        per_seq[prefix] = s
        for cond in pooled:                       # pool for overall micro-average
            for f in ["tp", "fp", "fn"]:
                pooled[cond][f] += agg[cond][f]
            pooled[cond]["iou"] += agg[cond]["iou"]
            pooled[cond]["rec"].append(agg[cond]["rec"])

        bit = s["CLEAN"]["R"] - s["UNSTAB"]["R"]
        hlp = s["STAB"]["R"] - s["UNSTAB"]["R"]
        ok_bit = bit >= cfg["bit_thresh"]; ok_help = hlp >= cfg["help_thresh"]
        verdict = "RQ1 holds" if (ok_bit and ok_help) else \
                  ("motion too mild" if not ok_bit else "no recovery")
        print(f"{prefix:<12}{len(frames):>7}{s['CLEAN']['R']:>9.3f}{s['UNSTAB']['R']:>10.3f}"
              f"{s['STAB']['R']:>8.3f}{bit:>+7.3f}{hlp:>+7.3f}  {verdict}")

    print("-" * 78)
    po = {k: summarize(v) for k, v in pooled.items()}
    bit = po["CLEAN"]["R"] - po["UNSTAB"]["R"]; hlp = po["STAB"]["R"] - po["UNSTAB"]["R"]
    print(f'{"POOLED":<12}{"":>7}{po["CLEAN"]["R"]:>9.3f}{po["UNSTAB"]["R"]:>10.3f}'
          f'{po["STAB"]["R"]:>8.3f}{bit:>+7.3f}{hlp:>+7.3f}')

    print("\n" + "=" * 60)
    print("POOLED detail (micro-averaged over all sequences):")
    print(f'{"cond":<8}{"P":>8}{"R":>8}{"F1":>8}{"mIoU":>8}')
    for c in ["CLEAN", "UNSTAB", "STAB"]:
        m = po[c]
        print(f"{c:<8}{m['P']:8.3f}{m['R']:8.3f}{m['F1']:8.3f}{m['mIoU']:8.3f}")
    print("=" * 60)
    print(f"RQ1 pooled  recall recovery (UNSTAB->STAB): {hlp:+.3f}")
    print(f"            F1     recovery               : {po['STAB']['F1']-po['UNSTAB']['F1']:+.3f}")
    n_hold = sum(1 for p, s in per_seq.items()
                 if (s['CLEAN']['R']-s['UNSTAB']['R']) >= cfg['bit_thresh']
                 and (s['STAB']['R']-s['UNSTAB']['R']) >= cfg['help_thresh'])
    print(f"Sequences where RQ1 holds: {n_hold}/{len(seqs)}")
    return per_seq, po


if __name__ == "__main__":
    run_all()
