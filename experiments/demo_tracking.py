"""
RQ2 Tracking Demo  --  "No filter" vs "Kalman"  (matches Julee's framing)
Maritime Obstacle Detection & Horizon Stabilization

Native footage, NO perturbation, NO warp -> no black wedges. Both panels run the
same frozen detector; the difference is only what tracks the boxes:

  LEFT  "No filter": greedy IoU association on RAW detections, no prediction, no
                     coasting -> IDs churn (a flicker = a new ID).
  RIGHT "Kalman"    : the RQ2 tracker (constant-velocity KF + association + coasting)
                     -> boxes smoothed, IDs persist through jitter/dropouts.

Boxes are colored by track ID, so ID churn is visible as flickering colors on the
left and stable colors on the right. The rising ID counter on each side is the
number of identities created so far -- lower on the Kalman side = fewer ID switches.

This is the qualitative companion to the +34% jitter result, and is directly
comparable to the teammate's "No filter vs Kalman" clip.
"""

import numpy as np, glob, cv2
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

CFG = {
    "model":   "/content/drive/MyDrive/maritime_runs/baseline_yolov8n/weights/best.onnx",
    "img_dir": "/content/unified_maritime/images/val",
    "conf":    0.25,
    "assoc_iou": 0.30, "max_age": 1, "min_hits": 2, "suppress_iou": 0.70,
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

def iou(a, b):
    ix1,iy1=max(a[0],b[0]),max(a[1],b[1]); ix2,iy2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,ix2-ix1)*max(0,iy2-iy1)
    ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua>0 else 0.0

# Kalman tracker 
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
class Kalman:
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
        return [(t.kf.box(), t.id) for t in self.tracks
                if t.tsu==0 or (t.hits>=self.c["min_hits"] and t.tsu<=self.c["max_age"])]

# No filter
class NoFilter:
    """Greedy IoU association on raw detections, no prediction / smoothing / coasting.
    A one-frame miss kills the track, so it re-appears with a fresh ID -> churn."""
    def __init__(self,c): self.c=c; self.prev=[]; self.nid=0
    def step(self,dets):
        pairs=[(iou(p[0],d),pi,di) for pi,p in enumerate(self.prev) for di,d in enumerate(dets)]
        pairs.sort(key=lambda p:p[0],reverse=True)
        mp,md={},{}
        for v,pi,di in pairs:
            if v<self.c["assoc_iou"] or pi in mp or di in md: continue
            mp[pi]=di; md[di]=self.prev[pi][1]
        cur=[]
        for di,d in enumerate(dets):
            tid=md.get(di)
            if tid is None: tid=self.nid; self.nid+=1
            cur.append((d,tid))
        self.prev=cur
        return cur

# drawing 
PALETTE=[(66,133,244),(219,68,55),(15,157,88),(244,180,0),(171,71,188),
         (0,172,193),(255,112,67),(158,157,36),(92,107,192),(240,98,146)]
def col(i): return PALETTE[i % len(PALETTE)]

def panel(img, tracks, scale, title, id_count):
    ph,pw=int(img.shape[0]*scale),int(img.shape[1]*scale)
    p=cv2.resize(img,(pw,ph))
    for box,tid in tracks:
        b=[int(v*scale) for v in box]; c=col(tid)
        cv2.rectangle(p,(b[0],b[1]),(b[2],b[3]),c,2)
        cv2.putText(p,f"id {tid}",(b[0],max(12,b[1]-4)),cv2.FONT_HERSHEY_SIMPLEX,0.45,c,1)
    cv2.rectangle(p,(0,0),(pw,30),(0,0,0),-1)
    cv2.putText(p,f"{title}   (IDs created: {id_count})",(8,21),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
    return p

def discover(c):
    imgs=sorted(glob.glob(f'{c["img_dir"]}/*.jpg'))
    usv=[p for p in imgs if Path(p).stem.startswith("usv_s")]
    s=defaultdict(list)
    for p in usv: s["_".join(Path(p).stem.split("_")[:2])+"_"].append(p)
    return {k:sorted(v) for k,v in sorted(s.items())}

def make_tracking_demo(cfg=CFG, prefix="usv_s49_", out_path="/content/demo_nofilter_vs_kalman.mp4",
                       fps_out=12, scale=0.6, max_frames=None):
    np.random.seed(cfg["seed"])
    model=YOLO(cfg["model"], task="detect")
    seqs=discover(cfg)
    if prefix not in seqs:
        raise SystemExit(f"{prefix} not found. Available: {list(seqs.keys())}")
    frames=seqs[prefix][:max_frames] if max_frames else seqs[prefix]
    nf, kf = NoFilter(cfg), Kalman(cfg)
    writer=None
    print(f"Rendering {prefix} ({len(frames)} frames) -> {out_path}")

    for fp in frames:
        img=cv2.imread(fp)
        dets=model.predict(img,conf=cfg["conf"],imgsz=640,verbose=False,
                          device=cfg["device"])[0].boxes.xyxy.cpu().numpy()
        left=nf.step([list(d) for d in dets])
        right=kf.step([list(d) for d in dets])
        pL=panel(img,left,scale,"No filter", nf.nid)
        pR=panel(img,right,scale,"Kalman", Track._n)
        sep=np.full((pL.shape[0],6,3),255,np.uint8)
        combined=cv2.hconcat([pL,sep,pR])
        if writer is None:
            writer=cv2.VideoWriter(out_path,cv2.VideoWriter_fourcc(*"mp4v"),
                                   fps_out,(combined.shape[1],combined.shape[0]))
        writer.write(combined)
    writer.release()
    print(f"Done: {out_path}")
    print(f"Final ID count -- No filter: {nf.nid}   Kalman: {Track._n}   "
          f"(lower Kalman = fewer ID switches = more stable tracking)")
    print("Inline display may need H.264:")
    print(f"  !ffmpeg -y -i {out_path} -vcodec libx264 -pix_fmt yuv420p {out_path.replace('.mp4','_h264.mp4')}")
    return out_path

if __name__ == "__main__":
    make_tracking_demo()
