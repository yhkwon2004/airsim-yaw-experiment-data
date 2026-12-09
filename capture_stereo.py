"""Collect actual synchronized AirSim stereo images on preassigned camera trajectories."""
import argparse
import csv
from hashlib import sha256
import json
from math import atan2, cos, degrees, radians, sin, sqrt
from pathlib import Path
from time import sleep

from airsim_rpc import AirSim, pose

SITES=(0,7,15,22,29,36,43,53)
SPLITS=("train","train","train","train","validation","validation","test","test")
MOTIONS={
    "straight":(0.,0.),
    "yaw_left":(-1.25,0.), "yaw_right":(1.25,0.),
    "lateral_left":(0.,-.17), "lateral_right":(0.,.17),
    "mixed_left":(-1.05,.15), "mixed_right":(1.05,-.15),
    "reversal":(1.20,0.),
}
CAMERAS=("2","1")
FRAMES=24


def decode(value):
    return {k.decode():decode(v) for k,v in value.items()} if isinstance(value,dict) else value


def yaw(q):
    x,y,z,w=(q[v] for v in ("x_val","y_val","z_val","w_val"))
    return degrees(atan2(2*(w*z+x*y),1-2*(y*y+z*z)))


def difference(value,previous):
    return (value-previous+180)%360-180


def capture(port,out,confirmation=False,evaluation=False,external=False):
    out.mkdir(parents=True,exist_ok=True)
    client=AirSim(port)
    saved=decode(client.call("simGetVehiclePose",""))
    cam=[decode(client.call("simGetCameraInfo",key,"")) for key in CAMERAS]
    base=cam[0]["pose"]["position"]
    b=sqrt(sum((cam[1]["pose"]["position"][k]-base[k])**2 for k in base))
    assert .24<b<.26 and cam[0]["fov"]==cam[1]["fov"]==90.0
    protocol=[dict(camera_name=x,image_type=0,pixels_as_float=False,compress=True) for x in CAMERAS]
    info=dict(renderer="AirSimNH DemoMapOptimized",version=client.call("getServerVersion"),
              file_format="Scene PNG stereo in one simGetImages call",cameras=CAMERAS,
              fov_x_deg=90., baseline_m=b,site_offsets_m=SITES,site_splits=SPLITS,
              motion_protocol=MOTIONS, episodes=len(SITES)*len(MOTIONS),
              frames_per_episode=FRAMES,vehicle_dynamics=False)
    offsets=(58,65,73) if confirmation else SITES
    splits=("confirmation",)*len(offsets) if confirmation else SPLITS
    motions={k:MOTIONS[k] for k in ("straight","yaw_left","yaw_right","lateral_left","mixed_right","reversal")} if confirmation else MOTIONS
    if evaluation:
        offsets=(-18,-8,80,91,102)
        splits=("neural_test",)*len(offsets)
    if external:
        offsets=(-44,-33,-25,110,116)
        splits=("neural_external",)*len(offsets)
    info.update(site_offsets_m=offsets,site_splits=splits,motion_protocol=motions,
                episodes=len(offsets)*len(motions),confirmation=confirmation,evaluation=evaluation)
    if evaluation or external:
        info.update(onset_frames=[4,6,8,10,12],yaw_multipliers=[.64,.87,1.07,1.24,1.46],
                    fwd_m_per_frame=[.18,.22,.27,.32],turn_lengths=[8,9,10,11],external=external)
    count=0
    pending=out/"manifest.partial.csv"
    try:
        with pending.open("w",encoding="utf-8",newline="") as f:
            log=csv.writer(f)
            log.writerow(("site","split","episode","motion","frame","left","right","left_sha256",
                          "right_sha256","left_time_ns","right_time_ns","x_m","y_m","z_m",
                          "yaw_deg","yaw_step_deg","label"))
            site_start=17 if external else 12 if evaluation else 9 if confirmation else 1
            for i,(loc,partition) in enumerate(zip(offsets,splits),site_start):
                for m,(motion,(angle,slide)) in enumerate(motions.items()):
                    name=f"s{i:02}_{motion}"
                    folder=out/"rgb"/name
                    folder.mkdir(parents=True,exist_ok=True)
                    x=saved["position"]["x_val"]+loc
                    y=saved["position"]["y_val"]+(.14 if i%2 else -.14)
                    z=saved["position"]["z_val"]-.76+(.06 if i%2 else -.06)
                    shift = (4.5 if i%2 else -4.5) if confirmation else (3 if i%2 else -3)
                    if evaluation or external:
                        shift=(-6,-2,4,7,-4)[i-site_start]
                    heading=yaw(saved["orientation"])+shift
                    start=(5,8,10)[i-9] if confirmation else 7
                    stop=start+12 if confirmation else 20
                    flip=start+6
                    rate=angle*(.70,1.15,1.38)[i-9] if confirmation else angle
                    if evaluation or external:
                        start=info['onset_frames'][(i+2*m)%5]
                        stop=start+info['turn_lengths'][(i+m)%4]
                        flip=(start+stop)//2
                        rate=angle*info['yaw_multipliers'][(2*i+m)%5]
                    previous=None
                    for frame in range(FRAMES):
                        if frame:
                            moving=start<=frame<stop
                            heading+=rate*(-1 if motion=="reversal" and frame>=flip else 1)*moving
                            fwd=.24 if i%2 else .30
                            if evaluation or external:
                                fwd=info['fwd_m_per_frame'][(i+m+frame//5)%4]
                            phi=radians(heading)
                            x+=fwd*cos(phi)-slide*moving*sin(phi)
                            y+=fwd*sin(phi)+slide*moving*cos(phi)
                        client.call("simSetVehiclePose",pose(x,y,z,heading),True,"")
                        sleep(.030)
                        left,right=map(decode,client.call("simGetImages",protocol,""))
                        if any((v["width"],v["height"])!=(256,144) for v in (left,right)):
                            raise RuntimeError(f"Unexpected stereo size in {name} at {frame}")
                        if abs(difference(yaw(left["camera_orientation"]),heading))>.25:
                            raise RuntimeError(f"Unexpected capture pose in {name} at {frame}")
                        orientation=yaw(left["camera_orientation"])
                        actual=difference(orientation,previous) if previous is not None else 0.
                        previous=orientation
                        state=0 if abs(actual)<=.35 else 1 if actual<0 else 2
                        files=[]; digests=[]
                        for side,record in (("l",left),("r",right)):
                            raw=bytes(record["image_data_uint8"])
                            if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                                raise RuntimeError(f"Invalid AirSim PNG in {name} at {frame}")
                            path=folder/f"{frame:02}_{side}.png"
                            path.write_bytes(raw)
                            files.append(path.relative_to(out).as_posix())
                            digests.append(sha256(raw).hexdigest())
                        pos=left["camera_position"]
                        log.writerow((i,partition,name,motion,frame,*files,*digests,
                                      left["time_stamp"],right["time_stamp"],pos["x_val"],pos["y_val"],
                                      pos["z_val"],orientation,actual,state))
                        count+=1
                    f.flush()
                    print(partition,name,"24 pairs",flush=True)
    finally:
        try:
            client.call("simSetVehiclePose",saved,True,"")
        finally:
            client.close()
    assert count==info["episodes"]*FRAMES
    pending.replace(out/"manifest.csv")
    info["pairs"]=count
    (out/"capture.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print("CAPTURE",count,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=41451)
    p.add_argument("--out",required=True,type=Path)
    split=p.add_mutually_exclusive_group()
    split.add_argument("--confirmation",action="store_true",help="Capture the separately reserved motion and location set.")
    split.add_argument("--evaluation",action="store_true",help="Capture five held-out locations for neural timing and accuracy.")
    split.add_argument("--external",action="store_true",help="Capture final external start positions on the same simulator map.")
    a=p.parse_args()
    capture(a.port,a.out,a.confirmation,a.evaluation,a.external)
