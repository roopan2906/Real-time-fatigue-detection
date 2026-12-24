#!/usr/bin/env bash
# =============================================================================
# Rebuild data/labels/features.csv from every labelled clip in data/videos/ plus
# simulated landmark sessions.  Idempotent: the CSV is rewritten from scratch.
#
#   bash scripts/build_dataset.sh              # full build (~2 min on 2 vCPU)
#   PY=.venv/bin/python bash scripts/build_dataset.sh
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python3}"
[ -x .venv/bin/python ] && PY=".venv/bin/python"
OUT="${OUT:-data/labels/features.csv}"
STRIDE_VIDEO="${STRIDE_VIDEO:-0.3}"   # one training window every 0.3 s of footage
STRIDE_SIM="${STRIDE_SIM:-1.0}"
SIM_SUBJECTS="${SIM_SUBJECTS:-6}"
SIM_MINUTES="${SIM_MINUTES:-18}"

rm -f "$OUT"

if compgen -G "data/videos/*_schedule.csv" >/dev/null; then
  for sched in data/videos/*_schedule.csv; do
    clip="${sched%_schedule.csv}.mp4"
    [ -f "$clip" ] || { echo "skip $sched (no matching mp4)"; continue; }
    # subject id: prefer the schedule's own column, fall back to the filename pattern
    subject="$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="subject") c=i} NR==2 && c {print $c}' "$sched")"
    case "$subject" in subject*) : ;; *) subject="" ;; esac   # reject junk from header-less schedules
    if [ -z "$subject" ]; then
      case "$clip" in
        *s2*) subject=subject2 ;;
        *s3*) subject=subject3 ;;
        *)    subject=subject1 ;;
      esac
    fi
    echo ">> $clip (subject=$subject)"
    "$PY" src/dataset_builder.py --video "$clip" --schedule "$sched" \
        --subject "$subject" --stride-seconds "$STRIDE_VIDEO" --append --out "$OUT" \
        2>/dev/null | grep -E "^(rows|drowsy \(1\)|wrote)" | tail -2
  done
else
  echo "!! no labelled clips found — run 'make render-clips' first" >&2
fi

echo ">> simulated sessions (${SIM_SUBJECTS} subjects, ${SIM_MINUTES} total minutes)"
"$PY" src/dataset_builder.py --simulate --subjects "$SIM_SUBJECTS" --minutes "$SIM_MINUTES" \
    --stride-seconds "$STRIDE_SIM" --append --out "$OUT" 2>/dev/null | tail -14

echo
"$PY" - "$OUT" <<'PY'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1])
print(f"FINAL: {len(df)} rows | {df.label.sum()} drowsy ({df.label.mean()*100:.1f}%) | "
      f"{df.subject.nunique()} subjects | {df.session.nunique()} sessions")
print(df.groupby(['source', 'label']).size().unstack(fill_value=0))
PY
