#!/usr/bin/env bash
# Task 1, seeds 43 and 44: every training run and eval for Exp 1, Exp 2 and H4.
#
#   bash scripts/run_task1_seeds.sh          two jobs on this machine's GPU
#   bash scripts/run_task1_seeds.sh 1        one job (GPU shared with someone else)
#
# Start it inside tmux on as many machines as you like. All machines share one
# job list (results/t1_report/claims/, on the shared home): each job is taken by
# exactly one lane, so machines never repeat work. Order: Exp 1, then H4, then
# Exp 2. A job = train one run (unless its checkpoint exists) + its 5 eval cells.
#
# Re-running is safe: finished cells and checkpoints are skipped, and claims held
# by dead lanes on THIS machine are released. A failed job stays marked
# (claims/<job>/failed) so no lane retries it in a loop; delete that folder to retry.
#
# Progress: results/t1_report/lane_<host>-<n>.log, training runs on W&B, and one
# W&B run per lane (group task1-report-seeds) with status and finished cells.
# When a lane runs out of jobs it re-runs collect_task1_report.py over seeds
# 42, 43, 44, so report.md has mean ± std once the last lane is done.
# DRY=1 prints the commands instead of running them; T1_OUT overrides the folder.

cd "$(dirname "$0")/.." || exit 1
source scripts/setup_env.sh   # simulator environment, not included (see README)
O=${T1_OUT:-results/t1_report}
mkdir -p "$O/claims"
if [ -z "$DRY" ] && ! nvidia-smi > /dev/null 2>&1; then   # e.g. driver/library mismatch: the machine needs a reboot
  echo "!!! no usable GPU on $(hostname): $(nvidia-smi 2>&1 | head -1). Use another machine."; exit 1
fi
NOISES="0,0 0.5,1.25 1,2.5 2,5 4,10"
R=${DRY:+echo}
H=$(hostname -s)

say() { echo "=== $(date '+%m-%d %H:%M') [$SLOT] $* ==="; }
wb() { [ -n "$DRY" ] && return 0; uv run python scripts/t1_wandb_log.py --group task1-report-seeds --lane "$SLOT" "$@" >/dev/null 2>&1 || true; }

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
  if [ -f "$f" ]; then wb --json "$f"; return 0; fi
  [ -n "$DRY" ] && return 0
  say "FAILED eval $cell @ $nz"; wb --status "FAILED eval $cell @ $nz"; return 1
}

cell_of() {  # m tr seed -> cell name (same as collect_task1_report.py)
  local m=$1 tr=$2 s=$3 t
  case $tr in clean) t=clean;; n1) t=n1_2.5;; n2) t=n2_5;; esac
  [ "$m" = ppo ] && echo "ppo-$t-s$s" || echo "hyb$m-$t-s$s"
}

done_job() {  # m tr seed: all 5 cells exist
  local c; c=$(cell_of "$1" "$2" "$3")
  for nz in $NOISES; do [ -f "$O/${c}_${nz/,/_}.json" ] || return 1; done
}

job() {  # m (ppo|025|05|10) tr (clean|n1|n2) seed: train unless done, then 5 evals
  local m=$1 tr=$2 s=$3 noise= tag= run task dir last extra= a=- cell c
  case $tr in n1) noise=1,2.5; tag=-noise1-2.5;; n2) noise=2,5; tag=-noise2-5;; esac
  cell=$(cell_of "$m" "$tr" "$s")
  if [ "$m" = ppo ] && [ "$tr" = clean ]; then          # trained earlier (Task1-Staged); eval only
    local id; case $s in 43) id=ytueo24l;; 44) id=b766t1kn;; *) say "no PPO clean run for seed $s"; return 1;; esac
    c=$(ckpt $id model_5999.pt); task=Noisy
  else
    if [ "$m" = ppo ]; then
      run=ppo-task1noisy$tag-s$s-hn; task=Noisy; dir=dual_task1_noisy; last=model_5999.pt
    else
      case $m in 025) a=0.25;; 05) a=0.5;; 10) a=1.0;; esac
      run=ppo-task1hybrid-residual-a$m$tag-s$s-hn; task=Hybrid; dir=dual_task1_hybrid; last=model_1499.pt
      extra="--agent.max-iterations 1500"
    fi
    c=$(ls logs/rsl_rl/$dir/*_$run/$last 2>/dev/null | tail -1)
    if [ -z "$c" ]; then
      say "train $run"
      wb --status "train $run"
      local ae=; [ "$a" != - ] && ae="HYB_ALPHA=$a"
      $R env $ae ${noise:+T1_RING_NOISE=$noise} MUJOCO_GL=egl uv run train DualArm-Task1-$task \
        --env.scene.num-envs 1024 --agent.seed $s $extra --agent.run-name $run
      c=$(ls logs/rsl_rl/$dir/*_$run/$last 2>/dev/null | tail -1)
      [ -n "$DRY" ] && c=logs/rsl_rl/$dir/DATE_$run/$last
      if [ -z "$c" ]; then say "FAILED training $run (no $last)"; wb --status "FAILED train $run"; return 1; fi
    fi
  fi
  local ok=0
  for nz in $NOISES; do ev "$cell" "$task" "$a" "$c" "$nz" || ok=1; done
  return $ok
}

# The job list, in priority order: Exp 1, H4, Exp 2; seeds interleaved.
JOBS=""
for s in 43 44; do JOBS+="ppo clean $s"$'\n'; done
for s in 43 44; do for m in 025 05 10; do JOBS+="$m clean $s"$'\n'; done; done
for s in 43 44; do for m in ppo 025 05 10; do JOBS+="$m n1 $s"$'\n'; done; done
for s in 43 44; do for m in ppo 025 05 10; do JOBS+="$m n2 $s"$'\n'; done; done

claim() {  # job key -> 0 if this lane now owns it
  local c=$O/claims/$1 h p
  if [ -d "$c" ]; then
    read -r h p < "$c/owner" 2>/dev/null
    [ -e "$c/failed" ] && return 1
    if [ "$h" = "$H" ] && ! kill -0 "$p" 2>/dev/null; then rm -rf "$c"; else return 1; fi   # dead lane on this machine
  fi
  mkdir "$c" 2>/dev/null || return 1                    # atomic: only one lane wins
  echo "$H $LANE_PID" > "$c/owner"
}

lane() {
  SLOT=$1
  {
    LANE_PID=$BASHPID
    say "start on $H"; wb --status "start"
    while read -r m tr s; do
      [ -z "$m" ] && continue
      done_job "$m" "$tr" "$s" && continue
      k="$m-$tr-s$s"
      claim "$k" || continue
      say "job $k"
      if ! job "$m" "$tr" "$s"; then [ -z "$DRY" ] && touch "$O/claims/$k/failed"; fi
    done <<< "$JOBS"
    say "no jobs left for this lane"
    if [ -z "$DRY" ]; then
      uv run python scripts/collect_task1_report.py "$O" --legacy results/noise_matrix --seeds 42,43,44 --h4 --wandb \
        --shards 1 > "$O/collect_$SLOT.txt" 2>&1
      grep "^Cells" "$O/collect_$SLOT.txt"
      wb --status "done" --file "$O/report.md" --file "$O/cells.csv"
    fi
  } 2>&1 | tee "$O/${DRY:+dry_}lane_$SLOT.log" | grep --line-buffered "^=== \|^Cells\|FAILED"
}

N=${1:-2}
for i in $(seq 1 "$N"); do lane "$H-$i" & sleep 20; done   # stagger so lanes don't race on the first claim/W&B call
wait
echo "=== $(date '+%m-%d %H:%M') $H: all lanes finished; logs in $O/lane_$H-*.log ==="
