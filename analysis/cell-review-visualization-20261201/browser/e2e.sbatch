#!/bin/bash
#SBATCH --job-name=crv-e2e
#SBATCH --partition=mib-dbia
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:30:00
#SBATCH --output=logs/e2e_%j.out
# usage (from the study dir): sbatch browser/e2e.sbatch [new|old|shots|all]
#   new    browser/e2e_vis.py: full (dpr 1, dpr 2, dpr 1 + IF cell outlines), noimg (both / HE / IF)
#   old    regression: the 11-25 real-browser checks (analysis/cell-review-ui-operation-20261125/browser/e2e.py) on this code
#   shots  the same views before (shadow copy with src/ of 1f469a8) and after, dpr 1 and 2 -> figures/
# Outputs: logs/e2e_*.json (not committed), figures/*.jpg
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
PY=/mnt/mib-dbia08_1/users/noa.ganeko/miniconda3/envs/cell-rg/bin/python
UI=/mnt/mib-dbia08_1/users/noa.ganeko/envs/uitest/bin/python
REPO=/mnt/mib-dbia08_1/users/noa.ganeko/projects/cell-registration-prototype-gpu
D=$REPO/analysis/cell-review-visualization-20261201
OLD=$REPO/analysis/cell-review-ui-operation-20261125
WHAT=${1:-all}
P=$((8700 + (SLURM_JOB_ID % 20) * 40))   # ports unique per job (several jobs may share a node)
cd $D
echo "== HEAD $(git rev-parse HEAD) on $(hostname) ($WHAT)"; git status --porcelain | head -20
BASE=/tmp/crv-e2e-$SLURM_JOB_ID; mkdir -p $BASE/auto
$PY $OLD/browser/prepare.py $BASE/auto 031-6_2 || exit 1
fresh() { local R=$BASE/$1; rm -rf $R; mkdir -p $R; cp -r $BASE/auto/031-6_2 $R/; echo $R; }
if [ "$WHAT" = new ] || [ "$WHAT" = all ]; then
  $UI browser/e2e_vis.py $(fresh full1) logs/e2e_full_dpr1.json --port $((P+1)) --dpr 1 --shots figures; echo "== full1 rc=$?"
  $UI browser/e2e_vis.py $(fresh full2) logs/e2e_full_dpr2.json --port $((P+2)) --dpr 2 --shots figures; echo "== full2 rc=$?"
  $UI browser/e2e_vis.py $(fresh cells) logs/e2e_full_cells.json --port $((P+3)) --dpr 1 --cells --shots figures --tag cells; echo "== cells rc=$?"
  for m in both HE IF; do
    CRV_NOIMG=$m $UI browser/e2e_vis.py $(fresh noimg$m) logs/e2e_noimg_$m.json --port $((P+4)) --dpr 1 --scenario noimg --shots figures; echo "== noimg $m rc=$?"
  done
fi
if [ "$WHAT" = old ] || [ "$WHAT" = all ]; then
  ( cd $OLD
    $UI browser/e2e.py $(fresh o1) $D/logs/e2e_old_dpr1.json --port $((P+11)) --dpr 1; echo "== old dpr1 rc=$?"
    $UI browser/e2e.py $(fresh o2) $D/logs/e2e_old_dpr2.json --port $((P+12)) --dpr 2; echo "== old dpr2 rc=$?"
    $UI browser/e2e.py $(fresh o3) $D/logs/e2e_old_cells.json --port $((P+13)) --dpr 1 --cells; echo "== old cells rc=$?"
    $UI browser/e2e.py $(fresh o4) $D/logs/e2e_old_tabs.json --port $((P+14)) --dpr 1 --tabs; echo "== old tabs rc=$?" )
fi
if [ "$WHAT" = shots ] || [ "$WHAT" = all ]; then
  SH=$BASE/shadow; mkdir -p $SH
  for e in $REPO/* ; do n=$(basename $e); [ "$n" = src ] || ln -s $e $SH/$n; done
  git -C $REPO archive 1f469a8 src | tar -x -C $SH
  for dpr in 1 2; do
    $UI browser/e2e_vis.py $(fresh sb$dpr) logs/e2e_shots_before_dpr$dpr.json --port $((P+20+dpr)) --dpr $dpr --scenario shots --shots figures --tag before --repo $SH
    echo "== shots before dpr$dpr rc=$?"
    $UI browser/e2e_vis.py $(fresh sa$dpr) logs/e2e_shots_after_dpr$dpr.json --port $((P+30+dpr)) --dpr $dpr --scenario shots --shots figures --tag after
    echo "== shots after dpr$dpr rc=$?"
  done
fi
$PY - <<'P'
import json, glob
for f in sorted(glob.glob("logs/e2e_*.json")):
    R = json.load(open(f)); print(f, sum(r["ok"] for r in R), "/", len(R), [r["check"] for r in R if not r["ok"]])
P
rm -rf $BASE
