"""Check the FTE result written by src/build.py.

- IPOPT must terminate normally (optimal / acceptable / the CPU-time or iteration cap set in build.py).
- positions must be (100, 15, 3) and finite.
- Reprojection error of the optimised 3D markers vs. the DeepLabCut 2D detections
  (likelihood > 0.4, same frames / marker mapping that build.py uses) is reported.
- PASS requires that median reprojection error to be <= 1.1x that of the authors' bundled result
  (data/results/traj_results.pickle) under the same metric; the 3D distance to it is reported.
"""
import argparse, glob, os, pickle, re, sys
import numpy as np
import cv2

sys.path.insert(0, '/AcinoSet/src')
from calib import utils  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--result'); ap.add_argument('--reference'); ap.add_argument('--solver_log'); ap.add_argument('--top_dir')
a = ap.parse_args()

ok = True
log = open(a.solver_log).read() if os.path.exists(a.solver_log) else ''
m = re.search(r'EXIT: (.*)', log)
exit_msg = m.group(1).strip() if m else 'no IPOPT EXIT line'
it = re.findall(r'Number of Iterations\.+: (\d+)', log)
print(f'[demo] IPOPT: {exit_msg} (iterations: {it[-1] if it else "?"})')
# build.py sets max_cpu_time=3600 (process CPU time, summed over BLAS threads) and tol=0.1;
# hitting the CPU budget is the authors' configured stopping rule and still yields a trajectory.
if not m or not any(k in exit_msg for k in ('Optimal Solution Found', 'Acceptable', 'Maximum CPU time', 'Maximum Number of Iterations')):
    ok = False

if not os.path.exists(a.result):
    print('[demo] result pickle missing'); print('[demo] RESULT: FAIL'); sys.exit(1)
res = pickle.load(open(a.result, 'rb'))
pos = np.asarray(res['positions'], dtype=float)
print(f'[demo] positions shape {pos.shape}, x shape {np.shape(res["x"])}')
if pos.shape != (100, 15, 3) or not np.all(np.isfinite(pos)):
    ok = False

# Reprojection error vs DLC measurements (mapping identical to build.py: pose l <-> markers[l-1]).
skel = pickle.load(open(os.path.join(a.top_dir, 'skeletons', 'new_human.pickle'), 'rb'))
markers = skel['markers']
K, D, R, t, _ = utils.load_scene(os.path.join(a.top_dir, 'data', '4_cam_scene_static_sba.json'))
D = D.reshape((-1, 4))
df = utils.create_dlc_points_2d_file(sorted(glob.glob(os.path.join(a.top_dir, 'data', '*.h5'))))
start_frame = 60


def reproj_errors(p):
    errs = []
    for c in range(len(K)):
        rvec = cv2.Rodrigues(R[c])[0]
        proj = cv2.fisheye.projectPoints(p.reshape(-1, 1, 3), rvec, t[c].reshape(3, 1), K[c], D[c])[0].reshape(p.shape[0], p.shape[1], 2)
        dc = df[(df['camera'] == c) & (df['likelihood'] > 0.4)]
        for n in range(p.shape[0]):
            dn = dc[dc['frame'] == n + start_frame]
            for l, mk in enumerate(markers):
                if mk == 'neck':
                    continue
                row = dn[dn['marker'] == mk]
                if len(row):
                    errs.append(np.linalg.norm(proj[n, l] - row[['x', 'y']].values[0].astype(float)))
    return np.array(errs)


errs = reproj_errors(pos)
print(f'[demo] reprojection error vs DLC (likelihood>0.4): {len(errs)} points, median {np.median(errs):.2f} px, mean {errs.mean():.2f} px')

# Trajectory extent and comparison with the authors' result.
print(f'[demo] root position frame 0: {np.round(pos[0,0],3)}, frame 99: {np.round(pos[-1,0],3)}')
if a.reference and os.path.exists(a.reference):
    ref = np.asarray(pickle.load(open(a.reference, 'rb'))['positions'], dtype=float)
    if ref.shape == pos.shape:
        d = np.linalg.norm(ref - pos, axis=2)
        print(f'[demo] vs. bundled data/results/traj_results.pickle: mean marker distance {d.mean():.4f} m, max {d.max():.4f} m')
        rerr = reproj_errors(ref)
        print(f'[demo] bundled authors result, same metric: median {np.median(rerr):.2f} px, mean {rerr.mean():.2f} px')
        # pass if our fit is not worse than the authors' shipped trajectory (+10 %)
        if np.median(errs) > 1.1 * np.median(rerr):
            ok = False
else:
    ok = False

print(f'[demo] RESULT: {"PASS" if ok else "FAIL"}')
sys.exit(0 if ok else 1)
