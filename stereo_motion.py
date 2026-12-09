"""Estimate camera yaw with calibrated stereo triangulation and temporal tracking."""
from dataclasses import dataclass

import cv2
import numpy as np

WIDTH, HEIGHT, BASELINE = 256, 144, .25
FOCAL = WIDTH / 2
CX, CY = (WIDTH-1)/2, (HEIGHT-1)/2
K = np.array([[FOCAL, 0, CX], [0, FOCAL, CY], [0, 0, 1]],dtype=np.float64)


@dataclass
class Trial:
    angle: float = np.nan
    count: int = 0
    ratio: float = 0
    residual: float = np.inf

    def reliable(self, points, ratio, residual):
        return self.count >= points and self.ratio >= ratio and self.residual <= residual


def make_matcher():
    return cv2.StereoSGBM_create(minDisparity=0,numDisparities=32,blockSize=5,
            P1=8*25,P2=32*25,disp12MaxDiff=1,uniquenessRatio=9,speckleWindowSize=35,
            speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def disparity(matcher,left,right):
    return matcher.compute(left,right).astype(np.float32)/16


def points(frame,depth):
    mask=((depth>1.4)&(depth<29)).astype(np.uint8)
    mask[:20]=0
    mask[133:]=0
    mask[:,:34]=0
    mask[:,249:]=0
    return cv2.goodFeaturesToTrack(frame,450,.006,4,mask=mask,blockSize=5)


def yaw_estimate(first,second,disp,check=False):
    marks=points(first,disp)
    if marks is None or len(marks)<8:
        return Trial()
    config=dict(winSize=(19,19),maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.01))
    moving,ok,_=cv2.calcOpticalFlowPyrLK(first,second,marks,None,**config)
    if moving is None:
        return Trial()
    a=marks.reshape(-1,2)
    b=moving.reshape(-1,2)
    valid=(ok.ravel()!=0)&(b[:,0]>=2)&(b[:,0]<WIDTH-2)&(b[:,1]>=2)&(b[:,1]<HEIGHT-2)
    if check:
        back,back_ok,_=cv2.calcOpticalFlowPyrLK(second,first,moving,None,**config)
        if back is None:
            return Trial()
        valid&=(back_ok.ravel()!=0)&(np.linalg.norm(back.reshape(-1,2)-a,axis=1)<.8)
    a,b=a[valid],b[valid]
    if len(a)<8:
        return Trial()
    xy=np.rint(a).astype(int)
    depth=FOCAL*BASELINE/disp[xy[:,1],xy[:,0]]
    xyz=np.column_stack(((a[:,0]-CX)*depth/FOCAL,(a[:,1]-CY)*depth/FOCAL,depth))
    xyz=np.ascontiguousarray(xyz,dtype=np.float64)
    b=np.ascontiguousarray(b,dtype=np.float64)
    cv2.setRNGSeed(996)
    ok,r,t,index=cv2.solvePnPRansac(xyz,b,K,None,iterationsCount=95,reprojectionError=1.2,
                                   confidence=.995,flags=cv2.SOLVEPNP_EPNP)
    if not ok or index is None or len(index)<7:
        return Trial()
    index=index[:,0]
    r,t=cv2.solvePnPRefineLM(xyz[index],b[index],K,None,r,t)
    matrix=cv2.Rodrigues(r)[0]
    angle=-np.degrees(np.arctan2(matrix[0,2],matrix[2,2]))
    projected,_=cv2.projectPoints(xyz[index],r,t,K,None)
    error=float(np.median(np.linalg.norm(projected.reshape(-1,2)-b[index],axis=1)))
    if not np.isfinite(angle) or abs(angle)>12:
        return Trial()
    return Trial(float(angle),len(index),len(index)/len(a),error)


def safe_angle(forward,reverse,left_synced,right_synced,points,ratio,tolerance):
    candidates=[]
    if left_synced and forward.reliable(points,ratio,.8):
        candidates.append((forward.angle,forward.count/(.2+forward.residual)))
    if right_synced and reverse.reliable(points,ratio,.8):
        candidates.append((-reverse.angle,reverse.count/(.2+reverse.residual)))
    if not candidates:
        return np.nan,"reject_geometry"
    if len(candidates)==2 and abs(candidates[0][0]-candidates[1][0])>tolerance:
        return np.nan,"reject_disagreement"
    return float(np.average([a for a,_ in candidates],weights=[q for _,q in candidates])),"stereo"


def guarded(trials,gru,params,enable_state=True):
    min_pts,fraction,tol,max_age,innovation=params
    estimates=[]
    reasons=[]
    prior=np.nan
    age=max_age+1
    for i,(f,r,previous_pair,current_pair,left_fresh) in enumerate(trials):
        if left_fresh:
            value,tag=safe_angle(f,r,previous_pair,current_pair,min_pts,fraction,tol)
        else:
            value,tag=np.nan,"reject_left_timing"
        if np.isfinite(value):
            prior,age=value,0
        else:
            age+=1
            if enable_state and np.isfinite(prior) and age<=max_age:
                # Do not let a new appearance cue switch direction without verified stereo.
                predicted=prior*0.90**age
                if left_fresh and abs(gru[i]-predicted) <= innovation:
                    value=.75*predicted+.25*gru[i]
                    tag="bounded_gru"
                else:
                    value=predicted
                    tag="bounded_state"
        estimates.append(value)
        reasons.append(tag)
    return np.asarray(estimates),reasons
