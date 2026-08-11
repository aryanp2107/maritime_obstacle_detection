"""
Demo Video Generator  --  A (baseline) vs D (combined) side-by-side
Maritime Obstacle Detection & Horizon Stabilization

Renders the qualitative companion to the ablation table. For one sequence, each
output frame is two panels:

  LEFT  (A): perturbed frame + RAW detections            -> tilted horizon, jittery,
                                                             dropping boxes
  RIGHT (D): stabilized frame + KALMAN-TRACKED boxes      -> leveled horizon, smooth,
                                                             coasting through dropouts

Same pipeline as config A and D of the ablation (same frozen detector, same
perturbation, simulated-IMU correction). Nothing is scored here -- it just draws.
"""

import numpy as np, glob, math, cv2
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

CFG = {
    "model":   "/content/drive/MyDrive/maritime_runs/baseline_yolov8n/weights/best.onnx",
    "img_dir": "/content/unified_maritime/images/val",
    "lbl_dir": "/content/unified_maritime/labels/val",

    "fps":        5.0,
    "hfov_deg":   80.0,
    "roll_amp_deg":  20.0, "roll_freq_hz":  0.25,
    "pitch_amp_deg": 10.0, "pitch_freq_hz": 0.15,
    "est_bias_deg":   0.5, "est_noise_deg": 1.0, "est_latency_fr": 1,

    "conf":       0.25,
    "assoc_iou":   0.30, "max_age": 1, "min_hits": 2, "suppress_iou": 0.70,
    "device":  "cpu", "seed": 0,
}

# --- repo config integration: override paths from configs/config.py when present ---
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

#  geometry / angles   
def build_K(w, h, fov):
    f = (w/2.0)/math.tan(math.radians(fov)/2.0)
    return np.array([[f,0,w/2.0],[0,f,h/2.0],[0,0,1.0]], float)
def R_pr(p, r):
    p, r = math.radians(p), math.radians(r)
    Rx = np.array([[1,0,0],[0,math.cos(p),-math.sin(p)],[0,math.sin(p),math.cos(p)]])
    Rz = np.array([[math.cos(r),-math.sin(r),0],[math.sin(r),math.cos(r),0],[0,0,1]])
    return Rz @ Rx
def perturb_H(p, r, K, Ki): return K @ R_pr(p, r) @ Ki
def correct_H(p, r, K, Ki): return K @ R_pr(p, r).T @ Ki
def warp(img, H):
    h, w = img.shape[:2]
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
def true_angle(i, c):
    t = i/c["fps"]
    return (c["pitch_amp_deg"]*math.sin(2*math.pi*c["pitch_freq_hz"]*t + 1.0),
            c["roll_amp_deg"] *math.sin(2*math.pi*c["roll_freq_hz"] *t))
def est_angles(n, c):
    out = []
    for i in range(n):
        s = max(0, i - c["est_latency_fr"]); p, r = true_angle(s, c)
        out.append((p + np.random.normal(c["est_bias_deg"], c["est_noise_deg"]),
                    r + np.random.normal(c["est_bias_deg"], c["est_noise_deg"])))
    return out
def iou(a, b):
    ix1,iy1 = max(a[0],b[0]),max(a[1],b[1]); ix2,iy2 = min(a[2],b[2]),min(a[3],b[3])
    inter = max(0,ix2-ix1)*max(0,iy2-iy1)
    ua = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua > 0 else 0.0

#  tracker 
def xyxy_to_cxcywh(b): x1,y1,x2,y2=b; return np.array([(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1],float)
def cxcywh_to_xyxy(s): cx,cy,w,h=s; return np.array([cx-w/2,cy-h/2,cx+w/2,cy+h/2],float)
class KF:
    def __init__(self, box):
        self.x=np.hstack([xyxy_to_cxcywh(box),[0.,0.]])
        self.P=np.diag([10,10,10,10,1e3,1e3]).astype(float)
        self.F=np.eye(6); self.F[0,4]=1.; self.F[1,5]=1.
        self.H=np.zeros((4,6)); self.H[0,0]=self.H[1,1]=self.H[2,2]=self.H[3,3]=1.
        self.Q=np.diag([1,1,1,1,1,1]).astype(float); self.R=np.diag([10,10,10,10]).astype(float)
    def predict(self): self.x=self.F@self.x; self.P=self.F@self.P@self.F.T+self.Q; return cxcywh_to_xyxy(self.x[:4])
    def update(self, box):
        z=xyxy_to_cxcywh(box); y=z-self.H@self.x; S=self.H@self.P@self.H.T+self.R
        Kg=self.P@self.H.T@np.linalg.inv(S); self.x=self.x+Kg@y; self.P=(np.eye(6)-Kg@self.H)@self.P
    def box(self): return cxcywh_to_xyxy(self.x[:4])
class Track:
    _n=0
    def __init__(self, box): self.kf=KF(box); self.id=Track._n; Track._n+=1; self.tsu=0; self.hits=1
    def predict(self): return self.kf.predict()
    def update(self, box): self.kf.update(box); self.tsu=0; self.hits+=1
    def miss(self): self.tsu+=1
class Sort:
    def __init__(self, c): self.c=c; self.tracks=[]; Track._n=0
    def _dedup(self):
        thr=self.c["suppress_iou"]; kill=set(); strg=lambda t:(t.hits,-t.tsu,-t.id)
        for i in range(len(self.tracks)):
            if self.tracks[i].id in kill: continue
            for j in range(i+1,len(self.tracks)):
                if self.tracks[j].id in kill: continue
                if iou(self.tracks[i].kf.box(),self.tracks[j].kf.box())>thr:
                    w=self.tracks[i] if strg(self.tracks[i])<strg(self.tracks[j]) else self.tracks[j]
                    kill.add(w.id)
        self.tracks=[t for t in self.tracks if t.id not in kill]
    def step(self, dets):
        for t in self.tracks: t.predict()
        pairs=[(iou(t.kf.box(),d),ti,di) for ti,t in enumerate(self.tracks) for di,d in enumerate(dets)]
        pairs.sort(key=lambda p:p[0], reverse=True)
        ut,ud,matches=set(),set(),[]
        for v,ti,di in pairs:
            if v<self.c["assoc_iou"] or ti in ut or di in ud: continue
            ut.add(ti); ud.add(di); matches.append((ti,di))
        for ti,di in matches: self.tracks[ti].update(dets[di])
        for ti,t in enumerate(self.tracks):
            if ti not in ut: t.miss()
        for di,d in enumerate(dets):
            if di not in ud: self.tracks.append(Track(d))
        self.tracks=[t for t in self.tracks if t.tsu<=self.c["max_age"]]
        self._dedup()
        out=[]
        for t in self.tracks:
            if t.tsu==0 or (t.hits>=self.c["min_hits"] and t.tsu<=self.c["max_age"]):
                out.append((t.kf.box(), t.tsu>0))
        return out

def discover(c):
    imgs=sorted(glob.glob(f'{c["img_dir"]}/*.jpg'))
    usv=[p for p in imgs if Path(p).stem.startswith("usv_s")]
    seqs=defaultdict(list)
    for p in usv: seqs["_".join(Path(p).stem.split("_")[:2])+"_"].append(p)
    return {k: sorted(v) for k,v in sorted(seqs.items())}


#  render 
def _crop_boxes(boxes, cx0, cy0, cw, ch):
    """Shift boxes into cropped-image coords and clip; drop degenerate ones."""
    out = []
    for box, color, th in boxes:
        x1, y1, x2, y2 = box
        x1, x2 = np.clip([x1-cx0, x2-cx0], 0, cw)
        y1, y2 = np.clip([y1-cy0, y2-cy0], 0, ch)
        if x2-x1 > 2 and y2-y1 > 2:
            out.append(([x1, y1, x2, y2], color, th))
    return out

def _panel(img, boxes, scale, title, subtitle):
    ph, pw = int(img.shape[0]*scale), int(img.shape[1]*scale)
    p = cv2.resize(img, (pw, ph))
    for box, color, th in boxes:
        b = [int(v*scale) for v in box]
        cv2.rectangle(p, (b[0], b[1]), (b[2], b[3]), color, th)
    cv2.rectangle(p, (0, 0), (pw, 30), (0, 0, 0), -1)
    cv2.putText(p, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.rectangle(p, (0, ph-24), (pw, ph), (0, 0, 0), -1)
    cv2.putText(p, subtitle, (8, ph-7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1)
    return p

def make_demo(cfg=CFG, prefix="usv_s68_", out_path="/content/demo_A_vs_D.mp4",
              fps_out=10, scale=0.6, show_gt=True, crop=0.12, max_frames=None):
    np.random.seed(cfg["seed"])
    model = YOLO(cfg["model"], task="detect")
    seqs = discover(cfg)
    if prefix not in seqs:
        raise SystemExit(f"{prefix} not found. Available: {list(seqs.keys())}")
    frames = seqs[prefix][:max_frames] if max_frames else seqs[prefix]

    def det(im):
        return model.predict(im, conf=cfg["conf"], imgsz=640, verbose=False,
                             device=cfg["device"])[0].boxes.xyxy.cpu().numpy()
    def gt(fp, w, h):
        lp = Path(f'{cfg["lbl_dir"]}/{Path(fp).stem}.txt')
        if not lp.exists(): return []
        out = []
        for ln in lp.read_text().splitlines():
            q = ln.split()
            if len(q) < 5: continue
            cx,cy,bw,bh = float(q[1])*w, float(q[2])*h, float(q[3])*w, float(q[4])*h
            out.append([cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2])
        return out
    def txf(boxes, H, w, h):
        o = []
        for x1,y1,x2,y2 in boxes:
            pts = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],float).reshape(-1,1,2)
            t = cv2.perspectiveTransform(pts, H).reshape(-1,2)
            nx1,nx2 = np.clip([t[:,0].min(),t[:,0].max()],0,w); ny1,ny2 = np.clip([t[:,1].min(),t[:,1].max()],0,h)
            if nx2-nx1>2 and ny2-ny1>2: o.append([nx1,ny1,nx2,ny2])
        return o

    im0 = cv2.imread(frames[0]); H, W = im0.shape[:2]
    K = build_K(W, H, cfg["hfov_deg"]); Ki = np.linalg.inv(K)
    est = est_angles(len(frames), cfg); trk = Sort(cfg)
    cx0, cy0 = int(W*crop), int(H*crop)            
    cw, ch = W - 2*cx0, H - 2*cy0
    writer = None
    print(f"Rendering {prefix} ({len(frames)} frames) -> {out_path}")

    for i, fp in enumerate(frames):
        img = cv2.imread(fp)
        p_t, r_t = true_angle(i, cfg); Hp = perturb_H(p_t, r_t, K, Ki)
        p_e, r_e = est[i];             Hc = correct_H(p_e, r_e, K, Ki)
        pert = warp(img, Hp); stab = warp(pert, Hc)
        dA = det(pert); dD = det(stab); outD = trk.step(dD)

        boxesA = [(b, (0,0,255), 2) for b in dA]          
        boxesD = [(b, (0,255,255) if c else (255,255,0), 3 if c else 2) for b, c in outD]  
        if show_gt:
            gt0 = gt(fp, W, H)
            boxesA += [(b, (0,200,0), 1) for b in txf(gt0, Hp, W, H)]
            boxesD += [(b, (0,200,0), 1) for b in txf(gt0, Hc@Hp, W, H)]

        pertC = pert[cy0:cy0+ch, cx0:cx0+cw]
        stabC = stab[cy0:cy0+ch, cx0:cx0+cw]
        boxesA = _crop_boxes(boxesA, cx0, cy0, cw, ch)
        boxesD = _crop_boxes(boxesD, cx0, cy0, cw, ch)

        pA = _panel(pertC, boxesA, scale, "A: BASELINE (unstabilized)",
                    f"pitch {p_t:+.0f}  roll {r_t:+.0f}   red=raw det  green=GT")
        pD = _panel(stabC, boxesD, scale, "D: STABILIZED + KALMAN",
                    "cyan=tracked  yellow=coasting  green=GT")
        sep = np.full((pA.shape[0], 6, 3), 255, np.uint8)
        combined = cv2.hconcat([pA, sep, pD])

        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, fps_out,
                                     (combined.shape[1], combined.shape[0]))
        writer.write(combined)

    writer.release()
    print(f"Done: {out_path}")
    print("Inline display in Colab may need H.264. If it won't play, re-encode:")
    print(f"  !ffmpeg -y -i {out_path} -vcodec libx264 -pix_fmt yuv420p {out_path.replace('.mp4','_h264.mp4')}")
    return out_path


if __name__ == "__main__":
    make_demo()
