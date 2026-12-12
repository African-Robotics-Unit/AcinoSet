---
venue: IROS
year: 2022
repo: African-Robotics-Unit__AcinoSet
url: https://github.com/African-Robotics-Unit/AcinoSet
commit: 983e436
paper: Improving 3D Markerless Pose Estimation of Animals in the Wild using Low-Cost Cameras
languages: Python, Jupyter Notebook, MATLAB (minor)
ros: none
upstream_docker: "Dockerfile broken (unpinned continuumio/miniconda3; conda env create fails at pip step: PyQt5-sip 12.13 sdist needs gcc, not in image)"
replication_files: docker/Dockerfile.demo, docker/demo/run_demo.sh, docker/demo/check_result.py
base_image: condaforge/mambaforge:4.12.0-0
gpu_required: "no"
data: "bundled (data/, ~1.1 GB tracked: DLC 2D keypoints h5, SBA camera scene json, authors' traj_results.pickle)"
demo: src/build.py (unmodified) runs Full Trajectory Estimation (pyomo + IPOPT) on 100 frames x 15 markers x 2 fisheye cameras of the bundled human sequence; check_result.py validates the trajectory vs DLC detections and the authors' bundled result
run_command: docker build --progress=plain -f docker/Dockerfile.demo -t osrr/african-robotics-unit__acinoset:demo . && docker run --rm --name osrr_acinoset osrr/african-robotics-unit__acinoset:demo
result: success
result_detail: "FTE solved (29300 vars, IPOPT 651 iters, stopped by authors' 3600 s CPU-time cap after ~21 min wall); positions (100,15,3); median reprojection 52.9 px vs 68.0 px for the authors' bundled result, mean 3D distance to it 6.7 cm; RESULT: PASS"
fixes: replaced unpinned Anaconda-defaults env with conda-forge env pinned to mid-2022 (py3.7.12, ipopt 3.14, pyomo 6.4, numpy 1.21, pandas 1.3, pyqt 5.12 from conda instead of pip); symlinked ipopt to the authors' hard-coded /opt/anaconda3/pkgs/ipopt-3.12.13-hfed70e2_1/bin/ipopt; headless Qt/matplotlib (offscreen, Agg); demo wrapper preserves the bundled reference result before build.py overwrites it
image_size: 4.39 GB
build_minutes: ~10
work_minutes: ~75 (two sessions; first one interrupted)
date: "2026-12-04"
---

## Summary

The repository contains the code for the IROS 2022 paper. It is a fork of AcinoSet that was reworked for low-cost fisheye cameras, some on panning mounts. The core method is Full Trajectory Estimation (FTE): a pyomo nonlinear program solved with IPOPT that fits a kinematic skeleton to the DeepLabCut 2D keypoints from all cameras at once. No neural network is trained, because the DLC detections are precomputed and bundled. The upstream Dockerfile no longer builds. A replication image (`docker/Dockerfile.demo`) runs `src/build.py` unmodified on the bundled 2-camera human sequence on CPU in about 21 minutes. It then checks the output and prints `[demo] RESULT: PASS`.

## Repository

- `src/build.py`: the runnable FTE pipeline. It loads `skeletons/new_human.pickle`, `data/4_cam_scene_static_sba.json` (2 fisheye cameras) and `data/*.h5` (DLC output for 2 cameras). It optimises frames 60..159 (N=100) with IPOPT (MUMPS, limited-memory Hessian, tol 0.1, max_iter 1000, max_cpu_time 3600) and writes `data/results/traj_results.pickle`. The IPOPT path is hard-coded to the authors' machine.
- `src/calib/`: calibration, triangulation, bundle adjustment and I/O. `src/pan_compensation.py` handles the panning cameras. `src/gui.py` is a Tk GUI.
- The notebooks and `all_optimizations.py` come from the original AcinoSet and import `lib.*`, which is no longer in the repo. `analyse.py` and `testing.py` use Windows absolute paths. None of these run as-is.
- Upstream Docker: `Dockerfile`, `docker/Dockerfile.acinoset(.cui)`, `run_acinoset.sh`. They use unpinned `continuumio/miniconda3` with the `conda_envs/acinoset.yml` env and have no entrypoint.
- One small MATLAB file is not needed for the method.

## Steps

1. **First session (interrupted, around 11:30 to 12:25, times approximate).** That session read the repo and wrote short notes on it. It then wrote `docker/Dockerfile.demo` with a conda-forge env pinned to mid-2022 and an ipopt symlink to the hard-coded path, plus `docker/demo/run_demo.sh` and `docker/demo/check_result.py`. It built `osrr/african-robotics-unit__acinoset:demo` (final build at 12:23) and started a demo container. The agent process died before the log was written. It left a superseded 4.39 GB dangling demo image from an earlier build (12:02), which I removed. It had also started an upstream `Dockerfile` build that BuildKit kept running in the background.
2. **Second session (12:28).** I reviewed the leftover files. The notes match `build.py` (frames 60..159, N=100, 2 cameras, hard-coded ipopt path, IPOPT options). The Dockerfile and scripts are reasonable, so I reused them unchanged. The rebuild was fully cached.
3. **Upstream Dockerfile.** `docker build -f Dockerfile` attached to the still-running BuildKit job and failed after about 30 min of conda solving and installing:
   ```
   Collecting PyQt5-sip<13,>=12.13  Downloading PyQt5_sip-12.13.0.tar.gz
   error: command 'gcc' failed: No such file or directory: 'gcc'
   CondaEnvException: Pip failed
   ```
   The unpinned `pip: pyqt5` now resolves to a PyQt5-sip release with no cp37 wheel, and the image has no compiler. It also depends on the Anaconda `defaults` channel and an unpinned base image. In the replication image, pyqt comes from conda-forge (5.12) instead.
4. **Demo run (12:29 to 12:50).** `docker run --rm --name osrr_acinoset -v $PWD/out:/out ...`. The model is built with sympy and pyomo, then solved by IPOPT 3.14.12 with MUMPS: 29300 variables, 117k equality Jacobian nonzeros. The solve stopped with `EXIT: Maximum CPU time exceeded.` after 651 iterations. That is the authors' configured 3600 s CPU budget, which counts process CPU time across BLAS threads, so it took about 19 min of wall time on 16 cores. `build.py` still saves the trajectory, as it does for the authors. The checker then passed.

## Result

```
[demo] Running FTE trajectory optimisation (src/build.py, 100 frames, 15 markers, 2 cameras, IPOPT)
This is Ipopt version 3.14.12, running with linear solver MUMPS 5.2.1.
Total number of variables............................:    29300
Number of Iterations....: 651
EXIT: Maximum CPU time exceeded.
[demo] build.py exit code 0 after 1268 s
[demo] IPOPT: Maximum CPU time exceeded. (iterations: 651)
[demo] positions shape (100, 15, 3), x shape (100, 48)
[demo] reprojection error vs DLC (likelihood>0.4): 2800 points, median 52.94 px, mean 53.36 px
[demo] root position frame 0: [-0.114  6.124  0.21 ], frame 99: [-0.176  5.933  0.233]
[demo] vs. bundled data/results/traj_results.pickle: mean marker distance 0.0665 m, max 0.5420 m
[demo] bundled authors result, same metric: median 67.95 px, mean 54.21 px
[demo] RESULT: PASS
real	21m11.355s
```

Our trajectory is close to the one the authors shipped: mean marker distance 6.7 cm, with the subject about 6 m from the cameras. It fits the DLC detections at least as well as the authors' result under the same metric.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/African-Robotics-Unit__AcinoSet.git
cd African-Robotics-Unit__AcinoSet
docker build --progress=plain -f docker/Dockerfile.demo -t osrr/african-robotics-unit__acinoset:demo .
docker run --rm --name osrr_acinoset osrr/african-robotics-unit__acinoset:demo            # ~21 min on 16 cores
docker run --rm --name osrr_acinoset -v $PWD/out:/out osrr/african-robotics-unit__acinoset:demo  # also copies traj_results.pickle + log
```

## Limitations / notes

- CPU only. There is no GPU path and none is needed.
- IPOPT stops on the authors' CPU-time cap (`max_cpu_time=3600`), not on convergence to tol 0.1. The CPU time is summed over threads, so the wall time and the number of iterations reached depend on the core count, and results vary slightly between machines. The authors' bundled result appears to have the same property.
- The absolute reprojection errors (~50 px median) are large for both our run and the authors' result. `check_result.py` uses the same marker mapping as `build.py` (pose index l to markers[l-1], neck skipped), and the metric may include systematic offsets from the skeleton or marker mapping. The PASS criterion is relative: no worse than 1.1x the authors' bundled result.
- Only the FTE pipeline (`build.py`) was replicated. The original-AcinoSet notebooks (missing `lib/`), the Windows-path evaluation scripts, the GUI and pan compensation on the other sessions were not run.
- The IPOPT version differs from the authors' (3.14 here, 3.12.13 for the authors). The symlink only satisfies the hard-coded path.
