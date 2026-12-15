#!/usr/bin/env bash
# Task 1, seed 42: every remaining training run and eval for H1-H4, two jobs per GPU.
#
#   GPU 1:  bash scripts/run_task1_s42.sh A      (Exp 1/2 evals still missing, then H4 PPO | H4 hybrid a=0.25)
#   GPU 2:  bash scripts/run_task1_s42.sh B      (H4 hybrid a=0.5 | H4 hybrid a=1.0)
#
# Start each inside tmux. Safe to re-run at any time: trained checkpoints and
# finished eval cells (results/t1_report/<cell>_<pos>_<yaw>.json) are skipped.
# H4 = trained with 1 mm / 2.5 deg ring-pose noise, evaluated at all 5 test noise levels.
#
# Progress: results/t1_report/lane_<A1|A2|B1|B2>.log, training runs on W&B, and
# one W&B run per lane (group task1-report-s42) with its status and every
# finished cell. When a lane ends it re-runs collect_task1_report.py, so
# results/t1_report/report.md is up to date once the last lane is done.
# DRY=1 prints the commands instead of running them.

cd "$(dirname "$0")/.." || exit 1
source scripts/setup_env.sh   # simulator environment, not included (see README)
O=${T1_OUT:-results/t1_report}
mkdir -p "$O"
if [ -z "$DRY" ] && ! nvidia-smi > /dev/null 2>&1; then   # e.g. driver/library mismatch: the machine needs a reboot
  echo "!!! no usable GPU on $(hostname): $(nvidia-smi 2>&1 | head -1). Use another machine."; exit 1
fi
NOISES="0,0 0.5,1.25 1,2.5 2,5 4,10"
R=${DRY:+echo}

say() { echo "=== $(date '+%m-%d %H:%M') [$SLOT] $* ==="; }
wb() { [ -n "$DRY" ] && return 0; uv run python scripts/t1_wandb_log.py --lane "$SLOT" "$@" >/dev/null 2>&1 || true; }

ckpt() {  # wandb run id, checkpoint file -> local path (downloaded once)
  local d=logs/wandb_ckpts/$1 t=logs/wandb_ckpts/.tmp_$1_$$
  if [ ! -f "$d/$2" ] && [ -z "$DRY" ]; then
    uv run python - "$1" "$2" "$t" <<'PY' >&2 && mkdir -p "$d" && mv -f "$t/$2" "$d/$2"
import os, sys, wandb
a = wandb.Api()
e = os.environ.get("WANDB_ENTITY") or a.default_entity
a.run(f"{e}/csc413-dual-psm/{sys.argv[1]}").file(sys.argv[2]).download(root=sys.argv[3], replace=True)
PY
    rm -rf "$t"
  fi
  echo "$d/$2"
}

ev() {  # cell task alpha(- = none) checkpoint noise
  local cell=$1 task=DualArm-Task1-$2 a=$3 c=$4 nz=$5
  local f="$O/${cell}_${nz/,/_}.json"
  [ "$a" = - ] && a=
  [ -f "$f" ] && return 0
  say "eval $cell @ $nz"
  wb --status "eval $cell @ $nz"
  $R env ${a:+HYB_ALPHA=$a} T1_RING_NOISE=$nz uv run python scripts/eval_task1_report.py --task "$task" \
    --checkpoint "$c" --num-envs 256 --episodes 1024 --seed 1 --out "$f"
  if [ -f "$f" ]; then wb --json "$f"; elif [ -z "$DRY" ]; then say "FAILED eval $cell @ $nz"; wb --status "FAILED eval $cell @ $nz"; fi
}

# Exp 1 (trained without noise) and Exp 2 (trained with 2 mm / 5 deg): cell task alpha wandb-id checkpoint.
# The planner is the hybrid with alpha 0 (the residual is multiplied by zero).
EXP="planner          Hybrid 0    2i2o3swl model_1500.pt
ppo-clean-s42    Noisy  -    xyh5dx7r model_5999.pt
hyb025-clean-s42 Hybrid 0.25 2i2o3swl model_1500.pt
hyb05-clean-s42  Hybrid 0.5  s6c9wrd2 model_1499.pt
hyb10-clean-s42  Hybrid 1.0  em4ew2qg model_1499.pt
ppo-n2_5-s42     Noisy  -    yaawjpdq model_5999.pt
hyb025-n2_5-s42  Hybrid 0.25 5vdwu3b5 model_1499.pt
hyb05-n2_5-s42   Hybrid 0.5  wzib2he1 model_1499.pt
hyb10-n2_5-s42   Hybrid 1.0  kstnh1xv model_1499.pt"

exp_evals() {
  while read -r cell task a id file; do
    for nz in $NOISES; do
      [ -f "$O/${cell}_${nz/,/_}.json" ] && continue
      ev "$cell" "$task" "$a" "$(ckpt "$id" "$file")" "$nz"
    done
  done <<< "$EXP"
}

h4() {  # ppo | 025 | 05 | 10: train with 1/2.5 noise unless done, then eval at every test noise
  local m=$1 run task dir last extra a cell c
  if [ "$m" = ppo ]; then
    run=ppo-task1noisy-noise1-2.5-s42-hn; task=Noisy; dir=dual_task1_noisy
    last=model_5999.pt; extra=; a=-; cell=ppo-n1_2.5-s42
  else
    case $m in 025) a=0.25;; 05) a=0.5;; 10) a=1.0;; *) say "bad method $m"; return 1;; esac
    run=ppo-task1hybrid-residual-a$m-noise1-2.5-s42-hn; task=Hybrid; dir=dual_task1_hybrid
    last=model_1499.pt; extra="--agent.max-iterations 1500"; cell=hyb$m-n1_2.5-s42
  fi
  c=$(ls logs/rsl_rl/$dir/*_$run/$last 2>/dev/null | tail -1)
  if [ -z "$c" ]; then
    say "train $run"
    wb --status "train $run"
    local ae=; [ "$a" != - ] && ae="HYB_ALPHA=$a"
    $R env $ae T1_RING_NOISE=1,2.5 MUJOCO_GL=egl uv run train DualArm-Task1-$task \
      --env.scene.num-envs 1024 --agent.seed 42 $extra --agent.run-name $run
    c=$(ls logs/rsl_rl/$dir/*_$run/$last 2>/dev/null | tail -1)
    [ -n "$DRY" ] && c=logs/rsl_rl/$dir/DATE_$run/$last
    if [ -z "$c" ]; then say "FAILED training $run (no $last), skipping its evals"; wb --status "FAILED train $run"; return 1; fi
  fi
  for nz in $NOISES; do ev "$cell" "$task" "$a" "$c" "$nz"; done
}

finish() {
  say "lane done"
  [ -n "$DRY" ] && return 0
  uv run python scripts/collect_task1_report.py "$O" --legacy results/noise_matrix --seeds 42 --h4 --wandb \
    --shards 1 > "$O/collect_$SLOT.txt" 2>&1
  grep "^Cells" "$O/collect_$SLOT.txt"
  wb --status "done" --file "$O/report.md" --file "$O/cells.csv"
}

lane() {  # slot, then the steps it runs in order
  SLOT=$1; shift
  { say "start on $(hostname)"; wb --status "start"; for s in "$@"; do eval "$s"; done; finish; } \
    2>&1 | tee "$O/${DRY:+dry_}lane_$SLOT.log" | grep --line-buffered "^=== \|^Cells\|FAILED"
}

case "${1:-}" in
  A) lane A1 exp_evals "h4 ppo" & lane A2 "h4 025" & ;;
  B) lane B1 "h4 05" & lane B2 "h4 10" & ;;
  A1) lane A1 exp_evals "h4 ppo" & ;;   # one lane on its own, e.g. to restart it while the other keeps going
  A2) lane A2 "h4 025" & ;;
  B1) lane B1 "h4 05" & ;;
  B2) lane B2 "h4 10" & ;;
  *) echo "usage: bash scripts/run_task1_s42.sh A|B   (one per GPU, inside tmux; A1/A2/B1/B2 runs one lane)"; exit 1 ;;
esac
wait
echo "=== $(date '+%m-%d %H:%M') $1 finished; logs in $O/lane_$1*.log ==="
