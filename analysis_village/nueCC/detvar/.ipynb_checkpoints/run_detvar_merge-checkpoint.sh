#!/bin/bash
# run_detvar_merge.sh — merge the grid output of DetVar tables, make their selection tables, and
# (by default) delete the merged df. One command for any number of tables; safe under nohup.
#
#   nohup bash analysis_village/nueCC/detvar/run_detvar_merge.sh cv_nofm dent_nofm > merge.log 2>&1 &
#
# Arguments: table names = grid output names without the 'detvar_' prefix (cv, p5_gain, cv_nofm, ...).
#   --keep        keep the merged dfs (default: delete after a successful selection; ~2 GB no-FM, ~12 GB FM)
#   --ts T=DIR    use grid folder DIR for table T (default: the newest .../dfs/*__detvar_<T>)
# Run from anywhere; needs a valid token (htgettoken) when started.
set -uo pipefail

CAFPYANA=${CAFPYANA_DIR:-$HOME/cafpyana}
P=/exp/sbnd/data/users/castalyf/nue_sel/production_files/detvar
GRID=/pnfs/sbnd/scratch/users/$USER/cafpyana_out/dfs
XRD=root://fndca1.fnal.gov:1094
XRD_DFS=/pnfs/fnal.gov/usr/sbnd/scratch/users/$USER/cafpyana_out/dfs

KEEP=0; declare -A TS; TABLES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --keep) KEEP=1 ;;
    --ts)   shift; TS[${1%%=*}]=${1#*=} ;;
    -h|--help) sed -n 2,11p "$0"; exit 0 ;;
    *) TABLES+=("$1") ;;
  esac
  shift
done
[ ${#TABLES[@]} -eq 0 ] && { sed -n 2,11p "$0"; exit 1; }

cd "$CAFPYANA" || exit 1
source setup.sh > /dev/null 2>&1
echo "[$(date '+%F %T')] tables: ${TABLES[*]}   keep merged dfs: $KEEP   python: $(which python3)"

LISTING=$(xrdfs $XRD ls $XRD_DFS 2>&1) || { echo "xrdfs listing failed (token? run htgettoken): $LISTING"; exit 1; }
FAILED=()
for t in "${TABLES[@]}"; do
  echo; echo "================ $t  [$(date '+%F %T')] ================"
  htgettoken -a htvaultprod.fnal.gov -i sbnd > /dev/null 2>&1 || true      # refresh the token if possible
  dir=${TS[$t]:-$(echo "$LISTING" | grep -E "__detvar_${t}\$" | sort | tail -1 | xargs -r basename)}
  if [ -z "$dir" ]; then echo "  no grid folder *__detvar_${t} found — skipped"; FAILED+=("$t"); continue; fi
  jl=$P/joblists/detvar_$t.txt
  if [ ! -s "$jl" ]; then echo "  job list $jl missing — skipped"; FAILED+=("$t"); continue; fi
  out=$P/detvar_dfs/$t/detvar_$t.df
  echo "  grid folder: $dir   jobs: $(wc -l < $jl)   -> $out"
  mkdir -p "$(dirname "$out")"
  if [ -s "$out" ]; then
    echo "  merged df already exists — merge skipped"
  else
    python3 analysis_village/nueCC/makedf/merge_v2.py --input "$GRID/$dir/detvar_${t}_*.df" \
        --output "$out" --job-list "$jl" || { echo "  MERGE FAILED"; rm -f "$out"; FAILED+=("$t"); continue; }
  fi
  ( cd analysis_village/nueCC && python3 detvar/make_detvar_selection.py --key "$t" --redo ) \
      || { echo "  SELECTION FAILED (merged df kept)"; FAILED+=("$t"); continue; }
  if [ $KEEP -eq 0 ]; then rm -f "$out"; rmdir "$(dirname "$out")" 2>/dev/null; echo "  merged df deleted"; fi
done

echo; echo "[$(date '+%F %T')] done.  failed: ${FAILED[*]:-none}"
echo "next: cd $CAFPYANA/analysis_village/nueCC && python3 detvar/build_detsys_covariances.py"
[ ${#FAILED[@]} -eq 0 ]
