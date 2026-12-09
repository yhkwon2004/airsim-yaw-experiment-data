"""Confidence-weighted, depth-free planar camera yaw from sparse image tracks."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn


FOCAL = 128.0
CENTER = np.array((127.5,71.5), dtype=np.float32)
POINTS = 120
CHANNELS = 10
LK = dict(winSize=(17,17), maxLevel=2,
          criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 16, .015))
MASK = np.zeros((144,256), np.uint8)
MASK[17:130,13:243] = 255
MASK[62:81] = 0


class Tracker:
    def __init__(self):
        self.contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

    def gray(self, frame):
        return self.contrast.apply(frame)

    def extract(self, previous, current):
        """Return padded track observations, and unpadded points for diagnostics."""
        rows = np.zeros((POINTS, CHANNELS), dtype=np.float32)
        points = cv2.goodFeaturesToTrack(previous, POINTS, .008, 5, mask=MASK, blockSize=3)
        if points is None:
            return rows, np.empty((0,2)), np.empty((0,2))
        forward, status, photo = cv2.calcOpticalFlowPyrLK(previous,current,points,None,**LK)
        if forward is None:
            return rows, np.empty((0,2)), np.empty((0,2))
        back, returned, _ = cv2.calcOpticalFlowPyrLK(current,previous,forward,None,**LK)
        if back is None:
            return rows, np.empty((0,2)), np.empty((0,2))
        first, second = points[:,0], forward[:,0]
        cycle = np.linalg.norm(back[:,0]-first,axis=1)
        valid = ((status[:,0]!=0) & (returned[:,0]!=0) & np.isfinite(cycle) & (cycle<2.5)
                 & (second[:,0]>2) & (second[:,0]<253) & (second[:,1]>2) & (second[:,1]<141))
        a, b = first[valid], second[valid]
        p = (a-CENTER)/FOCAL
        q = (b-CENTER)/FOCAL
        r = q[:,1]/p[:,1]
        s = q[:,0]-r*p[:,0]
        xyp = np.rint(a).astype(np.intp)
        xyq = np.rint(b).astype(np.intp)
        left = previous[xyp[:,1],xyp[:,0]].astype(np.float32)/255
        right = current[xyq[:,1],xyq[:,0]].astype(np.float32)/255
        rows[:len(a)] = np.column_stack((p[:,0],p[:,1],s,1-r,r,cycle[valid],
                            photo[:,0][valid]/32,abs(left-right),q[:,0]-p[:,0],np.ones(len(a))))
        return rows,a,b


def planar_fit(rows, weights):
    """Fit yaw and relative sideways translation, with three robust updates."""
    x, _, s, a, ratio = rows[...,:5].unbind(-1)
    basis = torch.stack((a,ratio*x,ratio),-1)
    ridge = torch.diag(rows.new_tensor([.00003,.003,.001]))
    robust = weights
    for _ in range(3):
        weighted = basis.transpose(-1,-2)*robust.unsqueeze(-2)
        fitted = torch.linalg.solve(weighted@basis+ridge,weighted@s.unsqueeze(-1)).squeeze(-1)
        error = (s-(basis*fitted.unsqueeze(-2)).sum(-1)).abs()
        robust = weights*(.0035/error.clamp_min(.0035))
    k, c, d = fitted.unbind(-1)
    theta = torch.atan2(k-d,1+c)-torch.atan(k)
    return torch.rad2deg(theta.clamp(-.14,.14))


class TrackNet(nn.Module):
    def __init__(self, residual=False):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(9,16),nn.SiLU(),nn.Linear(16,16),nn.SiLU())
        self.score = nn.Linear(32,1)
        self.delta = nn.Linear(16,1) if residual else None
        self.register_buffer('gain',torch.tensor([1,1,32,8,1,.8,1,3,32.]))

    def weights(self, rows):
        valid = rows[...,9]
        encoded = self.encoder(rows[...,:9]*self.gain)
        pooled = (encoded*valid[...,None]).sum(-2)/valid.sum(-1,keepdim=True).clamp_min(1)
        context = pooled.unsqueeze(-2).expand_as(encoded)
        learned = .05+.95*torch.sigmoid(self.score(torch.cat((encoded,context),-1)).squeeze(-1))
        return valid*learned,pooled

    def forward(self, rows):
        weights, pooled = self.weights(rows)
        angle = planar_fit(rows,weights)
        if self.delta is not None:
            angle = angle+.24*torch.tanh(self.delta(pooled)[...,0])
        return angle


@dataclass
class Observation:
    angle: float
    count: int


def prediction(rows, name, net=None):
    count = int(rows[:,9].sum())
    if count<8:
        return Observation(float('nan'),count)
    if name=='sparse_median':
        return Observation(float(-np.degrees(np.arctan(np.median(rows[:count,8])))),count)
    points = torch.from_numpy(rows)
    angle = (planar_fit(points,points[:,9]/(1+points[:,5]**2)) if name=='planar'
             else net(points))
    return Observation(float(angle),count)


def self_check():
    # Exact yaw-only projections should recover the correct sign and magnitude.
    x,y = np.meshgrid(np.linspace(-.7,.7,10),np.linspace(.14,.41,10))
    for degrees in (-1.25,1.25):
        theta = np.deg2rad(degrees)
        depth = .4+6*y
        den = x*np.sin(theta)+np.cos(theta)-.06/depth
        x2 = (x*np.cos(theta)-np.sin(theta)+.018/depth)/den
        r = 1/den
        obs = np.zeros((100,10),np.float32)
        obs[:,[0,1,2,3,4,9]] = np.stack((x.ravel(),y.ravel(),(x2-r*x).ravel(),(1-r).ravel(),r.ravel(),np.ones(100)),1)
        assert abs(prediction(obs,'planar').angle-degrees)<.05


if __name__=='__main__':
    self_check()
