"""
RQ1 Amplitude Sweep
Maritime Obstacle Detection & Horizon Stabilization

Answers "why that amplitude?" honestly: instead of reporting RQ1 at a single
perturbation level, run the A/B/C/D ablation across a range of roll/pitch
amplitudes and plot recall vs motion severity.

Expected story (and the point of the figure):
  * at MILD motion, baseline (A) barely drops, so stabilization (B) has little to
    recover -> B and A nearly coincide.
  * as motion grows, A collapses while B holds up -> the B-A gap widens.
This turns "we picked 30 deg" into "stabilization's benefit scales with motion,
here is the whole curve" -- and shows which amplitude is worth demoing.

Detector frozen; same invariants as the four-config harness. Recall-only (the
headline metric) for speed; capped frames/sequence by default.
"""

import numpy as np, glob, math, cv2, random
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

CFG = {
    "model":   "/content/drive/MyDrive/maritime_runs/baseline_yolov8n/weights/best.onnx",
    "img_dir": "/content/unified_maritime/images/val",
    "lbl_dir": "/content/unified_maritime/labels/val",
    "max_frames_per_seq": 80,       # capped for sweep speed; raise for final figure

    "fps":        5.0, "hfov_deg": 80.0,
    "roll_freq_hz": 0.25, "pitch_freq_hz": 0.15,
    "est_bias_deg": 0.5, "est_noise_deg": 1.0, "est_latency_fr": 1,

    "conf": 0.25, "gt_iou": 0.50,
    "assoc_iou": 0.30, "max_age": 1, "min_hits": 2, "suppress_iou": 0.70,
    "device": "cpu", "seed": 0,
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
    pass  # standalone / notebook use keeps the hardcoded defaults above


# roll/pitch amplitude pairs to sweep (roll : pitch ~ 2 : 1)
AMPS = [(5, 3), (10, 5), (15, 8), (20, 10), (25, 13), (30, 15)]


# geometry / angles / boxes 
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
    return cv2.warpPerspective(img, H, (w,h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
def iou(a, b):
    ix1,iy1=max(a[0],b[0]),max(a[1],b[1]); ix2,iy2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,ix2-ix1)*max(0,iy2-iy1)
    ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua>0 else 0.0
def yolo_to_xyxy(lines, w, h):
    out=[]
    for ln in lines:
        p=ln.split()
        if len(p)<5: continue
        cx,cy,bw,bh=float(p[1])*w,float(p[2])*h,float(p[3])*w,float(p[4])*h
        out.append([cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2])
    return out
def transform_boxes(boxes, H, w, h):
    o=[]
    for x1,y1,x2,y2 in boxes:
        pts=np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],float).reshape(-1,1,2)
        t=cv2.perspectiveTransform(pts,H).reshape(-1,2)
        nx1,nx2=np.clip([t[:,0].min(),t[:,0].max()],0,w); ny1,ny2=np.clip([t[:,1].min(),t[:,1].max()],0,h)
        if nx2-nx1>2 and ny2-ny1>2: o.append([nx1,ny1,nx2,ny2])
    return o
def recall_hits(dets, gts, thr):
    tp=0
    for g in gts:
        if any(iou(d,g)>=thr for d in dets): tp+=1
    return tp, len(gts)-tp
def true_angle(i, c):
    t=i/c["fps"]
    return (c["_pitch"]*math.sin(2*math.pi*c["pitch_freq_hz"]*t+1.0),
            c["_roll"] *math.sin(2*math.pi*c["roll_freq_hz"] *t))
def est_angles(n, c):
    out=[]
    for i in range(n):
        s=max(0,i-c["est_latency_fr"]); p,r=true_angle(s,c)
        out.append((p+np.random.normal(c["est_bias_deg"],c["est_noise_deg"]),
                    r+np.random.normal(c["est_bias_deg"],c["est_noise_deg"])))
    return out

#  tracker (lite)
def _cc(b): x1,y1,x2,y2=b; return np.array([(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1],float)
def _xy(s): cx,cy,w,h=s; return np.array([cx-w/2,cy-h/2,cx+w/2,cy+h/2],float)
class KF:
    def __init__(self,box):
        self.x=np.hstack([_cc(box),[0.,0.]]); self.P=np.diag([10,10,10,10,1e3,1e3]).astype(float)
        self.F=np.eye(6); self.F[0,4]=1.; self.F[1,5]=1.
        self.H=np.zeros((4,6)); self.H[0,0]=self.H[1,1]=self.H[2,2]=self.H[3,3]=1.
        self.Q=np.diag([1,1,1,1,1,1]).astype(float); self.R=np.diag([10,10,10,10]).astype(float)
    def predict(self): self.x=self.F@self.x; self.P=self.F@self.P@self.F.T+self.Q; return _xy(self.x[:4])
    def update(self,box):
        z=_cc(box); y=z-self.H@self.x; S=self.H@self.P@self.H.T+self.R
        Kg=self.P@self.H.T@np.linalg.inv(S); self.x=self.x+Kg@y; self.P=(np.eye(6)-Kg@self.H)@self.P
    def box(self): return _xy(self.x[:4])
class Track:
    _n=0
    def __init__(self,box): self.kf=KF(box); self.id=Track._n; Track._n+=1; self.tsu=0; self.hits=1
    def predict(self): return self.kf.predict()
    def update(self,box): self.kf.update(box); self.tsu=0; self.hits+=1
    def miss(self): self.tsu+=1
class Sort:
    def __init__(self,c): self.c=c; self.tracks=[]; Track._n=0
    def _dedup(self):
        thr=self.c["suppress_iou"]; kill=set(); strg=lambda t:(t.hits,-t.tsu,-t.id)
        for i in range(len(self.tracks)):
            if self.tracks[i].id in kill: continue
            for j in range(i+1,len(self.tracks)):
                if self.tracks[j].id in kill: continue
                if iou(self.tracks[i].kf.box(),self.tracks[j].kf.box())>thr:
                    w=self.tracks[i] if strg(self.tracks[i])<strg(self.tracks[j]) else self.tracks[j]; kill.add(w.id)
        self.tracks=[t for t in self.tracks if t.id not in kill]
    def step(self,dets):
        for t in self.tracks: t.predict()
        pairs=[(iou(t.kf.box(),d),ti,di) for ti,t in enumerate(self.tracks) for di,d in enumerate(dets)]
        pairs.sort(key=lambda p:p[0],reverse=True)
        ut,ud,ms=set(),set(),[]
        for v,ti,di in pairs:
            if v<self.c["assoc_iou"] or ti in ut or di in ud: continue
            ut.add(ti); ud.add(di); ms.append((ti,di))
        for ti,di in ms: self.tracks[ti].update(dets[di])
        for ti,t in enumerate(self.tracks):
            if ti not in ut: t.miss()
        for di,d in enumerate(dets):
            if di not in ud: self.tracks.append(Track(d))
        self.tracks=[t for t in self.tracks if t.tsu<=self.c["max_age"]]; self._dedup()
        return [t.kf.box() for t in self.tracks
                if t.tsu==0 or (t.hits>=self.c["min_hits"] and t.tsu<=self.c["max_age"])]

def discover(c):
    imgs=sorted(glob.glob(f'{c["img_dir"]}/*.jpg'))
    usv=[p for p in imgs if Path(p).stem.startswith("usv_s")]
    s=defaultdict(list)
    for p in usv: s["_".join(Path(p).stem.split("_")[:2])+"_"].append(p)
    return {k:(sorted(v)[:c["max_frames_per_seq"]] if c["max_frames_per_seq"] else sorted(v))
            for k,v in sorted(s.items())}


#  one amplitude -> recalls 
def ablation_recall(cfg, model, seqs, clean_cache):
    """Return recall for A,B,C,D at the amplitude currently set in cfg['_roll']/['_pitch']."""
    def det(im):
        return model.predict(im, conf=cfg["conf"], imgsz=640, verbose=False,
                             device=cfg["device"])[0].boxes.xyxy.cpu().numpy()
    acc={k:[0,0] for k in ["A","B","C","D"]}   # [tp, fn]
    for prefix, frames in seqs.items():
        im0=cv2.imread(frames[0]); H,W=im0.shape[:2]
        K=build_K(W,H,cfg["hfov_deg"]); Ki=np.linalg.inv(K)
        est=est_angles(len(frames),cfg); trkC,trkD=Sort(cfg),Sort(cfg)
        for i,fp in enumerate(frames):
            img=cv2.imread(fp)
            gt0=yolo_to_xyxy(Path(f'{cfg["lbl_dir"]}/{Path(fp).stem}.txt').read_text().splitlines()
                             if Path(f'{cfg["lbl_dir"]}/{Path(fp).stem}.txt').exists() else [], W, H)
            p_t,r_t=true_angle(i,cfg); Hp=perturb_H(p_t,r_t,K,Ki)
            p_e,r_e=est[i];           Hc=correct_H(p_e,r_e,K,Ki)
            pert=warp(img,Hp); stab=warp(pert,Hc)
            gt_p=transform_boxes(gt0,Hp,W,H); gt_s=transform_boxes(gt0,Hc@Hp,W,H)
            dP=det(pert); dS=det(stab)
            oC=trkC.step(dP); oD=trkD.step(dS)
            for k,dets,gts in [("A",dP,gt_p),("B",dS,gt_s),("C",oC,gt_p),("D",oD,gt_s)]:
                tp,fn=recall_hits(list(dets),gts,cfg["gt_iou"]); acc[k][0]+=tp; acc[k][1]+=fn
    return {k:(v[0]/max(1,v[0]+v[1])) for k,v in acc.items()}


def sweep(cfg=CFG, amps=AMPS, out="/content/rq1_amplitude_sweep.png"):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    model=YOLO(cfg["model"], task="detect")
    seqs=discover(cfg)
    nfr=sum(len(v) for v in seqs.values())
    print(f"{len(seqs)} sequences, {nfr} frames/amplitude, {len(amps)} amplitudes\n")

    # CLEAN ceiling (amplitude-independent) once
    def det(im): return model.predict(im,conf=cfg["conf"],imgsz=640,verbose=False,
                                       device=cfg["device"])[0].boxes.xyxy.cpu().numpy()
    ctp=cfn=0
    for prefix,frames in seqs.items():
        im0=cv2.imread(frames[0]); H,W=im0.shape[:2]
        for fp in frames:
            img=cv2.imread(fp)
            gt0=yolo_to_xyxy(Path(f'{cfg["lbl_dir"]}/{Path(fp).stem}.txt').read_text().splitlines()
                             if Path(f'{cfg["lbl_dir"]}/{Path(fp).stem}.txt').exists() else [],W,H)
            tp,fn=recall_hits(list(det(img)),gt0,cfg["gt_iou"]); ctp+=tp; cfn+=fn
    clean=ctp/max(1,ctp+cfn)
    print(f"CLEAN ceiling recall: {clean:.3f}\n")

    rows=[]
    print(f'{"roll":>5}{"pitch":>7}{"A":>8}{"B":>8}{"C":>8}{"D":>8}{"B-A":>8}')
    print("-"*52)
    for roll,pitch in amps:
        random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
        cfg["_roll"], cfg["_pitch"] = roll, pitch
        r=ablation_recall(cfg, model, seqs, None)
        rows.append((roll,pitch,r))
        print(f'{roll:>5}{pitch:>7}{r["A"]:>8.3f}{r["B"]:>8.3f}{r["C"]:>8.3f}'
              f'{r["D"]:>8.3f}{r["B"]-r["A"]:>+8.3f}')

    # plot
    xs=[roll for roll,_,_ in rows]
    fig,ax=plt.subplots(figsize=(9,5.5))
    ax.axhline(clean,ls="--",color="gray",lw=1.5,label=f"CLEAN ceiling ({clean:.2f})")
    for key,color,mk in [("A","#d62728","o"),("B","#1f77b4","s"),
                         ("C","#ff7f0e","^"),("D","#2ca02c","D")]:
        ax.plot(xs,[r[key] for _,_,r in rows],mk+"-",color=color,lw=2,ms=7,
                label={"A":"A baseline","B":"B stabilized (RQ1)",
                       "C":"C kalman","D":"D combined"}[key])
    ax.set_xlabel("roll amplitude (deg)  [pitch = roll/2]")
    ax.set_ylabel("recall")
    ax.set_title("RQ1 amplitude sweep: stabilization benefit vs motion severity")
    ax.grid(alpha=0.3); ax.legend(loc="lower left"); fig.tight_layout()
    fig.savefig(out,dpi=130); plt.close(fig)
    print(f"\nPlot saved: {out}")
    print("Read: where B pulls away from A = where stabilization earns its keep.")
    return rows, clean


if __name__ == "__main__":
    sweep()
