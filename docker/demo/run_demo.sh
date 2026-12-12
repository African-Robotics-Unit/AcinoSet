#!/bin/bash
# Headless AcinoSet FTE demo: runs src/build.py (unmodified) on the bundled data and checks the output.
set -o pipefail
cd /AcinoSet
REF=/tmp/reference_traj_results.pickle
cp data/results/traj_results.pickle "$REF"      # build.py overwrites this file; keep the authors' copy
rm -f data/results/traj_results.pickle
mkdir -p logs
echo "[demo] Running FTE trajectory optimisation (src/build.py, 100 frames, 15 markers, 2 cameras, IPOPT)"
T0=$(date +%s)
(cd src && python build.py --top_dir /AcinoSet) 2>&1 | tee /tmp/build_output.log
RC=$?
echo "[demo] build.py exit code $RC after $(( $(date +%s) - T0 )) s"
python /AcinoSet/docker/demo/check_result.py \
    --result data/results/traj_results.pickle --reference "$REF" \
    --solver_log /tmp/build_output.log --top_dir /AcinoSet
RES=$?
if [ -d /out ]; then cp data/results/traj_results.pickle /tmp/build_output.log /out/ 2>/dev/null; fi
exit $RES
