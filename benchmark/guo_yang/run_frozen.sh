#!/bin/bash
# One shot on Brev: set up, test, frozen speed-up run, results tarball, then power off.
# The machine powers off 20 minutes after this script ends FOR ANY REASON (finished, failed, crashed).
cd "$(dirname "$0")"
TOP=$(pwd)
finish() { echo "[$(date)] script ended; powering off in 20 minutes (results: $TOP/frozen-results.tgz)"; sleep 1200; sudo -n shutdown -h now; }
trap finish EXIT
echo "[$(date)] start in $TOP"
sudo -n true 2>/dev/null && echo "sudo ok: automatic power-off will work" || echo "WARNING: no passwordless sudo, the machine will NOT power off by itself"
if [ ! -d venv ]; then
  python3 -m venv venv || { sudo -n apt-get update -qq && sudo -n apt-get install -y -qq python3-venv && python3 -m venv venv; } || exit 1
fi
. venv/bin/activate
pip install -q --upgrade pip
pip install -q numpy scipy "quimb>=1.8,<2" "jax[cpu]>=0.4.30,<1" || exit 1
cd qs
python benchmark/guo_yang/test_mixed_fit.py --hans ../hans > ../test.log 2>&1
grep -q "ALL OK" ../test.log && echo "test: ALL OK" || { echo "TEST FAILED:"; tail -20 ../test.log; exit 1; }
python benchmark/guo_yang/frozen_speedup.py --hans ../hans
