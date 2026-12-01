#!/bin/bash
#SBATCH --job-name=crv-pytest
#SBATCH --partition=mib-dbia
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=analysis/cell-review-visualization-20261201/logs/pytest_%j.out
# usage: sbatch pytest.sbatch [new|all]   (new = only tests_crv incl. slow; all = every existing suite + the cell-review suites + tests_cro + tests_crv)
export OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
PY=/mnt/mib-dbia08_1/users/noa.ganeko/miniconda3/envs/cell-rg/bin/python
cd /mnt/mib-dbia08_1/users/noa.ganeko/projects/cell-registration-prototype-gpu
echo "== HEAD $(git rev-parse HEAD)"; git status --porcelain | head -20
if [ "$1" = "all" ]; then
  echo "== existing suite (tests/)"
  $PY -m pytest -q -p no:cacheprovider tests 2>&1 | tail -4
  echo "== frozen study tests: graph-matching-adoption-separation-20261014"
  (cd analysis/graph-matching-adoption-separation-20261014 && $PY -m pytest -q -p no:cacheprovider tests 2>&1 | tail -3)
  echo "== frozen study tests: contextual-graph-uot-20261008"
  (cd analysis/contextual-graph-uot-20261008 && $PY -m pytest -q -p no:cacheprovider tests 2>&1 | tail -3)
  echo "== region-cell-matching-20261113 (tests_rcm)"
  $PY -m pytest -q -p no:cacheprovider analysis/region-cell-matching-20261113/tests_rcm 2>&1 | tail -4
  echo "== cell-review-explorer-20261117 (tests_crx, all)"
  $PY -m pytest -q -p no:cacheprovider analysis/cell-review-explorer-20261117/tests_crx -W ignore 2>&1 | tail -6
  echo "== cell-review-annotation-20261118 (tests_cra, all)"
  $PY -m pytest -q -p no:cacheprovider analysis/cell-review-annotation-20261118/tests_cra -W ignore 2>&1 | tail -6
  echo "== whole-cell-segmentation-20261118 (tests_wcs, all)"
  $PY -m pytest -q -p no:cacheprovider analysis/whole-cell-segmentation-20261118/tests_wcs -W ignore -rs 2>&1 | tail -6
  echo "== cell-review-ui-operation-20261125 (tests_cro, all)"
  $PY -m pytest -q -p no:cacheprovider analysis/cell-review-ui-operation-20261125/tests_cro -W ignore -rs 2>&1 | grep -vE "pyarrow|Arrow|st.iframe|components.v1.html|ScriptRunContext" | tail -8
fi
echo "== this study (tests_crv, all)"
$PY -m pytest -q -p no:cacheprovider analysis/cell-review-visualization-20261201/tests_crv -W ignore -rs 2>&1 | grep -vE "pyarrow|Arrow|st.iframe|components.v1.html|ScriptRunContext" | tail -150
