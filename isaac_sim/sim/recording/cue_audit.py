"""Pre-recording cue-hiding audit (evaluation-only geometry; never used by localization).
Run: scripts/venv_python.sh -m sim.recording.cue_audit [manifest]"""
import json, sys, numpy as np

from concurrent.futures import ProcessPoolExecutor
from sim.recording.eval_geometry import episode_geometry
from sim.robot.diff_drive import build_trajectory, load_robot_config
from sim.sensors.lidar_config import firing_azimuths_deg, firing_period_s, load_lidar_config
L=load_lidar_config(); AZ=firing_azimuths_deg(L); TOF=np.arange(360)*firing_period_s(L)
m=json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'manifests/s1_phase0.json')); T={t['traj_id']:t for t in m['trajectories']}; C=load_robot_config()
def run(e):
    t=T[e['traj_id']]; tr=build_trajectory(t['start_pose'], t['segments_world'], C, duration=60.0)
    g=episode_geometry(e,tr,AZ,TOF)
    sel60=np.arange(0,360,6); sel120=np.arange(0,360,3)
    vis60=g['cue_clear'][:,sel60].any(1); blk60=(g['cue_clear'][:,sel60]&~g['cue_blocked'][:,sel60]).sum(1)==0
    hid60=vis60&blk60  # scans where every selected cue ray is blocked
    cov60=g['occ_mask'][:,sel60].sum(1)
    return e['episode_id'], e['category'], int(vis60.sum()), int(hid60.sum()), int((g['cue_blocked'].any(1)).sum()), float(cov60.mean()), int(cov60.max()), int((cov60>0).sum())
if __name__ == '__main__':
  with ProcessPoolExecutor(12) as ex: res=list(ex.map(run, m['episodes']))
  for r in res: print(*r)
  a=np.array([r[3] for r in res]); print("episodes with >=1 fully hidden cue scan (60 beams):", (a>0).sum(), "/", len(a))
  print("mean beams covered per scan (60):", np.mean([r[5] for r in res]), "scans with >=1 covered:", np.mean([r[7] for r in res])/300)
