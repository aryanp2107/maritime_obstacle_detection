"""
Four-Config Ablation Harness  (RQ1 x RQ2 combined)
Maritime Obstacle Detection & Horizon Stabilization  --  the deliverable table

Runs ONE frozen detector (best.onnx) over the SAME synthetically-perturbed frames,
four ways, toggling stabilization x Kalman:

    config  stab  kalman   isolates
      A      off    off    baseline under motion
      B      on     off    RQ1  (stabilization alone)          -> B vs A
      C      off    on     RQ2  (Kalman alone)                 -> C vs A
      D      on     on     combined system                     -> D vs A, D vs B, D vs C
    CLEAN     -      -      no perturbation (reference ceiling)

Design invariants (what makes the table fair):
  * one detector, never retrained; only the two toggles change.
  * the perturbation angle theta(i) is identical across all four configs; the noisy
    correction angle theta_hat(i) is precomputed once per frame and shared by B and D.
  * A & C detect on the perturbed frame; B & D on the stabilized frame (2 detector
    calls/frame, shared). GT is transformed by the SAME homography applied to the
    pixels in each config, then scored.
  * stabilization is SIMULATED IMU-guided: correction uses theta_hat = true angle +
    bias + noise + latency (a sensor model), never the ground-truth angle.

Outputs: the A/B/C/D/CLEAN detection table (R,P,F1,mIoU) + the RQ2 mechanism detail
(jitter raw->smoothed, dropout recovery, ghosts) for the tracked configs C and D.
"""

import numpy as np, glob, math, cv2, random
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

# - CONFIG -
CFG = {
    "model":   "/content/drive/MyDrive/maritime_runs/baseline_yolov8n/weights/best.onnx",
    "img_dir": "/content/unified_maritime/images/val",
    "lbl_dir": "/content/unified_maritime/labels/val",
    "max_frames_per_seq": None,     # None = all; set int for a quick pass

    "fps":        5.0,
    "hfov_deg":   80.0,
    # perturbation (validated "motion bites" amplitudes)
    "roll_amp_deg":  30.0, "roll_freq_hz":  0.25,
    "pitch_amp_deg": 15.0, "pitch_freq_hz": 0.15,
    # simulated-IMU error for the corrector (B and D)
    "est_bias_deg":   0.5, "est_noise_deg": 1.0, "est_latency_fr": 1,

    # detection / scoring
    "conf":       0.25,
    "gt_iou":     0.50,
    # tracker (RQ2, locked)
    "assoc_iou":   0.30,
    "max_age":     1,
    "min_hits":    2,
    "suppress_iou":0.70,

    "device":  "cpu",
    "seed":    0,
}

# - repo config integration: override paths from configs/config.py when present -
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
    pass  # standalone / notebook use keeps the hardcoded defaults above


# - geometry -
def build_K(w, h, fov):
    f = (w/2.0)/math.tan(math.radians(fov)/2.0)
    return np.array([[f,0,w/2.0],[0,f,h/2.0],[0,0,1.0]], float)

def R_pr(p_deg, r_deg):
    p, r = math.radians(p_deg), math.radians(r_deg)
    Rx = np.array([[1,0,0],[0,math.cos(p),-math.sin(p)],[0,math.sin(p),math.cos(p)]])
    Rz = np.array([[math.cos(r),-math.sin(r),0],[math.sin(r),math.cos(r),0],[0,0,1]])
    return Rz @ Rx

def perturb_H(p, r, K, Ki): return K @ R_pr(p, r) @ Ki
def correct_H(p, r, K, Ki): return K @ R_pr(p, r).T @ Ki
def warp(img, H):
    h, w = img.shape[:2]
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))

def yolo_to_xyxy(lines, w, h):
    out = []
    for ln in lines:
        p = ln.split()
        if len(p) < 5: continue
        cx, cy, bw, bh = float(p[1])*w, float(p[2])*h, float(p[3])*w, float(p[4])*h
        out.append([cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2])
    return np.array(out, float).reshape(-1, 4)

def transform_boxes(boxes, H, w, h):
    out = []
    for x1, y1, x2, y2 in boxes:
        pts = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], float).reshape(-1,1,2)
        tp = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        nx1, nx2 = np.clip([tp[:,0].min(), tp[:,0].max()], 0, w)
        ny1, ny2 = np.clip([tp[:,1].min(), tp[:,1].max()], 0, h)
        if nx2-nx1 > 2 and ny2-ny1 > 2:
            out.append([nx1, ny1, nx2, ny2])
    return np.array(out, float).reshape(-1, 4)

def iou(a, b):
    ix1, iy1 = max(a[0],b[0]), max(a[1],b[1])
    ix2, iy2 = min(a[2],b[2]), min(a[3],b[3])
    inter = max(0, ix2-ix1)*max(0, iy2-iy1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0

def score(dets, gts, thr):
    matched, tp, ious = set(), 0, []
    for d in dets:
        best, bi = -1, thr
        for gi, g in enumerate(gts):
            if gi in matched: continue
            v = iou(d, g)
            if v >= bi: best, bi = gi, v
        if best >= 0: matched.add(best); tp += 1; ious.append(bi)
    return tp, len(dets)-tp, len(gts)-tp, ious



#  KF + tracker 
def xyxy_to_cxcywh(b):
    x1,y1,x2,y2 = b; return np.array([(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1], float)
def cxcywh_to_xyxy(s):
    cx,cy,w,h = s; return np.array([cx-w/2,cy-h/2,cx+w/2,cy+h/2], float)

class KF:
    def __init__(self, box):
        self.x = np.hstack([xyxy_to_cxcywh(box), [0.,0.]])
        self.P = np.diag([10,10,10,10,1e3,1e3]).astype(float)
        self.F = np.eye(6); self.F[0,4]=1.; self.F[1,5]=1.
        self.H = np.zeros((4,6)); self.H[0,0]=self.H[1,1]=self.H[2,2]=self.H[3,3]=1.
        self.Q = np.diag([1,1,1,1,1,1]).astype(float)
        self.R = np.diag([10,10,10,10]).astype(float)
    def predict(self):
        self.x = self.F@self.x; self.P = self.F@self.P@self.F.T + self.Q
        return cxcywh_to_xyxy(self.x[:4])
    def update(self, box):
        z = xyxy_to_cxcywh(box); y = z - self.H@self.x
        S = self.H@self.P@self.H.T + self.R
        Kg = self.P@self.H.T@np.linalg.inv(S)
        self.x = self.x + Kg@y; self.P = (np.eye(6)-Kg@self.H)@self.P
        return cxcywh_to_xyxy(self.x[:4])
    def box(self): return cxcywh_to_xyxy(self.x[:4])

class Track:
    _n = 0
    def __init__(self, box, f):
        self.kf = KF(box); self.id = Track._n; Track._n += 1
        self.tsu = 0; self.hits = 1
        self.history = [(f, np.array(box,float), self.kf.box())]
    def predict(self): return self.kf.predict()
    def update(self, box, f):
        sm = self.kf.update(box); self.tsu = 0; self.hits += 1
        self.history.append((f, np.array(box,float), sm))
    def miss(self, f):
        self.tsu += 1; self.history.append((f, None, self.kf.box()))

class Sort:
    def __init__(self, c):
        self.c = c; self.tracks = []; self.archive = []; Track._n = 0
    def _dedup(self):
        thr = self.c["suppress_iou"]; kill = set()
        strg = lambda t: (t.hits, -t.tsu, -t.id)
        for i in range(len(self.tracks)):
            if self.tracks[i].id in kill: continue
            for j in range(i+1, len(self.tracks)):
                if self.tracks[j].id in kill: continue
                if iou(self.tracks[i].kf.box(), self.tracks[j].kf.box()) > thr:
                    w = self.tracks[i] if strg(self.tracks[i]) < strg(self.tracks[j]) else self.tracks[j]
                    kill.add(w.id)
        if kill:
            self.archive.extend(t for t in self.tracks if t.id in kill)
            self.tracks = [t for t in self.tracks if t.id not in kill]
    def step(self, dets, f):
        for t in self.tracks: t.predict()
        pairs = [(iou(t.kf.box(), d), ti, di)
                 for ti, t in enumerate(self.tracks) for di, d in enumerate(dets)]
        pairs.sort(key=lambda p: p[0], reverse=True)
        ut, ud, matches = set(), set(), []
        for v, ti, di in pairs:
            if v < self.c["assoc_iou"] or ti in ut or di in ud: continue
            ut.add(ti); ud.add(di); matches.append((ti, di))
        for ti, di in matches: self.tracks[ti].update(dets[di], f)
        for ti, t in enumerate(self.tracks):
            if ti not in ut: t.miss(f)
        for di, d in enumerate(dets):
            if di not in ud: self.tracks.append(Track(d, f))
        self.archive.extend(t for t in self.tracks if t.tsu > self.c["max_age"])
        self.tracks = [t for t in self.tracks if t.tsu <= self.c["max_age"]]
        self._dedup()
        out = []
        for t in self.tracks:
            if t.tsu == 0 or (t.hits >= self.c["min_hits"] and t.tsu <= self.c["max_age"]):
                out.append((t.kf.box(), t.tsu > 0))
        return out


# angles 
def true_angle(i, c):
    t = i/c["fps"]
    return (c["pitch_amp_deg"]*math.sin(2*math.pi*c["pitch_freq_hz"]*t + 1.0),
            c["roll_amp_deg"] *math.sin(2*math.pi*c["roll_freq_hz"] *t))

def est_angles(n, c):
    """Precompute the noisy IMU estimate per frame ONCE (shared by B and D)."""
    out = []
    for i in range(n):
        src = max(0, i - c["est_latency_fr"])
        p, r = true_angle(src, c)
        out.append((p + np.random.normal(c["est_bias_deg"], c["est_noise_deg"]),
                    r + np.random.normal(c["est_bias_deg"], c["est_noise_deg"])))
    return out



#  metrics 
def gt_boxes(lbl, w, h):
    if not Path(lbl).exists(): return []
    return list(yolo_to_xyxy(Path(lbl).read_text().splitlines(), w, h))

def track_accel(tracks):
    def acc(cs):
        if len(cs) < 3: return []
        cs = np.array(cs); a = cs[2:]-2*cs[1:-1]+cs[:-2]
        return list(np.linalg.norm(a, axis=1))
    raw, sm = [], []
    for t in tracks:
        rr, ss, last = [], [], None
        for f, r, s in t.history:
            if r is not None and (last is None or f == last+1):
                rr.append(((r[0]+r[2])/2,(r[1]+r[3])/2))
                ss.append(((s[0]+s[2])/2,(s[1]+s[3])/2)); last = f
            else:
                raw += acc(rr); sm += acc(ss)
                if r is not None:
                    rr = [((r[0]+r[2])/2,(r[1]+r[3])/2)]; ss = [((s[0]+s[2])/2,(s[1]+s[3])/2)]; last = f
                else: rr, ss, last = [], [], None
        raw += acc(rr); sm += acc(ss)
    return raw, sm


def discover(c):
    imgs = sorted(glob.glob(f'{c["img_dir"]}/*.jpg'))
    usv = [p for p in imgs if Path(p).stem.startswith("usv_s")]
    seqs = defaultdict(list)
    for p in usv: seqs["_".join(Path(p).stem.split("_")[:2])+"_"].append(p)
    for k in seqs:
        seqs[k] = sorted(seqs[k])
        if c["max_frames_per_seq"]: seqs[k] = seqs[k][:c["max_frames_per_seq"]]
    return dict(sorted(seqs.items()))


#  ablation 
def run_ablation(cfg=CFG):
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    model = YOLO(cfg["model"], task="detect")
    seqs = discover(cfg)
    print(f"{len(seqs)} sequences | perturbation roll +/-{cfg['roll_amp_deg']} "
          f"pitch +/-{cfg['pitch_amp_deg']} deg | IMU noise {cfg['est_noise_deg']} deg\n")

    def det(im):
        return model.predict(im, conf=cfg["conf"], imgsz=640,
                             verbose=False, device=cfg["device"])[0].boxes.xyxy.cpu().numpy()

    # detection accumulators
    D = {k: {"tp":0,"fp":0,"fn":0,"iou":[]} for k in ["CLEAN","A","B","C","D"]}
    # RQ2 mechanism accumulators (C, D)
    M = {k: {"missed":0,"recov":0,"ghost":0} for k in ["C","D"]}
    jit = {k: {"raw":[], "sm":[]} for k in ["C","D"]}

    def add(k, dets, gts):
        tp, fp, fn, i = score(list(dets), list(gts), cfg["gt_iou"])
        D[k]["tp"]+=tp; D[k]["fp"]+=fp; D[k]["fn"]+=fn; D[k]["iou"]+=i

    def recov(k, out, raw, gts):
        coast = [b for b, c in out if c]
        for g in gts:
            if not any(iou(d, g) >= cfg["gt_iou"] for d in raw):
                M[k]["missed"] += 1
                if any(iou(b, g) >= cfg["gt_iou"] for b in coast): M[k]["recov"] += 1
        for b in coast:
            if not any(iou(b, g) >= cfg["gt_iou"] for g in gts): M[k]["ghost"] += 1

    for prefix, frames in seqs.items():
        im0 = cv2.imread(frames[0]); H, W = im0.shape[:2]
        K = build_K(W, H, cfg["hfov_deg"]); Ki = np.linalg.inv(K)
        est = est_angles(len(frames), cfg)
        trkC, trkD = Sort(cfg), Sort(cfg)

        for i, fp in enumerate(frames):
            img = cv2.imread(fp)
            gt0 = gt_boxes(f'{cfg["lbl_dir"]}/{Path(fp).stem}.txt', W, H)

            p_t, r_t = true_angle(i, cfg); Hp = perturb_H(p_t, r_t, K, Ki)
            p_e, r_e = est[i];             Hc = correct_H(p_e, r_e, K, Ki)

            pert = warp(img, Hp);               gt_p = list(transform_boxes(gt0, Hp, W, H))
            stab = warp(pert, Hc);              gt_s = list(transform_boxes(gt0, Hc@Hp, W, H))

            d_clean = det(img)
            d_pert  = det(pert)      # A, C
            d_stab  = det(stab)      # B, D

            add("CLEAN", d_clean, gt0)
            add("A", d_pert, gt_p)
            add("B", d_stab, gt_s)

            outC = trkC.step(d_pert, i); add("C", [b for b,_ in outC], gt_p); recov("C", outC, list(d_pert), gt_p)
            outD = trkD.step(d_stab, i); add("D", [b for b,_ in outD], gt_s); recov("D", outD, list(d_stab), gt_s)

        rC, sC = track_accel(trkC.tracks + trkC.archive); jit["C"]["raw"]+=rC; jit["C"]["sm"]+=sC
        rD, sD = track_accel(trkD.tracks + trkD.archive); jit["D"]["raw"]+=rD; jit["D"]["sm"]+=sD

    # report 
    def m(k):
        a = D[k]; tp,fp,fn = a["tp"],a["fp"],a["fn"]
        P = tp/max(1,tp+fp); R = tp/max(1,tp+fn); F1 = 2*P*R/max(1e-9,P+R)
        return R, P, F1, (float(np.mean(a["iou"])) if a["iou"] else 0.0)

    print("="*72)
    print(f'{"config":<16}{"stab":>5}{"klmn":>6}{"R":>9}{"P":>9}{"F1":>9}{"mIoU":>9}')
    print("-"*72)
    labels = [("CLEAN (ceiling)","-","-","CLEAN"), ("A (baseline)","off","off","A"),
              ("B (RQ1 stab)","on","off","B"), ("C (RQ2 kalman)","off","on","C"),
              ("D (combined)","on","on","D")]
    R = {}
    for name, s, kl, key in labels:
        r,p,f,mi = m(key); R[key] = r
        print(f"{name:<16}{s:>5}{kl:>6}{r:>9.3f}{p:>9.3f}{f:>9.3f}{mi:>9.3f}")
    print("="*72)
    print("Headline deltas (recall, under motion):")
    print(f"  RQ1  stabilization  (B - A): {R['B']-R['A']:+.3f}")
    print(f"  RQ2  kalman         (C - A): {R['C']-R['A']:+.3f}")
    print(f"  combined            (D - A): {R['D']-R['A']:+.3f}")
    print(f"  compose? D vs best single  : D {R['D']:.3f}  vs  max(B,C) {max(R['B'],R['C']):.3f}")
    print("-"*72)
    print("RQ2 mechanism detail (tracked configs):")
    for k in ["C","D"]:
        jr = np.mean(jit[k]["raw"]) if jit[k]["raw"] else 0
        js = np.mean(jit[k]["sm"])  if jit[k]["sm"]  else 0
        rec = M[k]["recov"]/max(1, M[k]["missed"])
        tag = "unstabilized stream" if k=="C" else "stabilized stream"
        print(f"  {k} ({tag}): jitter {jr:.1f}->{js:.1f} px ({100*(1-js/max(1e-9,jr)):+.0f}%)"
              f" | recovery {rec:.3f} ({M[k]['recov']}/{M[k]['missed']}) | ghosts {M[k]['ghost']}")
    print("="*72)
    return D, M, jit


if __name__ == "__main__":
    run_ablation()
