#!/bin/bash
# RECAP's algorithm 1 (pi*0.6, arXiv 2511.14759) with pi0.5 on LIBERO, stage by stage (docs/RL.md, "Advantage-conditioned
# improvement"). A stage whose result exists is skipped, so the script can be started again after an interruption.
#
#   1    V_pre on D_demo (eq. 1)                              recap_value.py   demonstrations of the suite's tasks
#   2    pi_pre on D_demo with eq. 3 and V_pre                recap_policy.py  from the pi0.5 base; ~30% of a task marked
#   per target task l:
#   3-5  pi_l^0 from pi_pre on the task's demonstrations, every frame marked (sec. V-D)
#   7    rollouts of pi_l^{k-1} added to D_l                  recap_collect.py and the policy's evaluation
#   8    V_l^k from V_pre on D_l, and the marks               recap_value.py   ~40% of the rollouts' frames; demonstrations all
#   9    pi_l^k from pi_pre on D_l with eq. 3 and V_l^k       recap_policy.py
#
# usage: recap_algorithm1.sh <output directory>
# paths (environment):
#   BASE           the pi0.5 base model.safetensors (the policy's and the value function's starting weights)
#   CKPT_DIR       a pi0.5 LIBERO checkpoint directory: the rollouts' architecture and action statistics
#   STATS          the dataset's norm_stats.json (default: $CKPT_DIR/assets/physical-intelligence/libero/norm_stats.json)
#   DEMOS          the demonstrations as experience sets, $DEMOS/task<k> (tools/data/libero_demonstrations.py)
#   LIBERO, SIM_PYTHON, LIBERO_CONFIG   the simulator's checkout, its Python, its configuration directory
#   OPENPI         openpi's src directory (the value function runs on the host's model)
#   FRT_TRAIN_LIB  libflashrt_train.so;  TOKENIZER (optional) the PaliGemma SentencePiece model
# the run (environment, with defaults):
#   TASKS="0 7"  K=2  EPISODES=128  EVAL=50  DEMO_TASKS="0 1 2 3 4 5 6 7 8 9"  DEVICES=0,1
#   ENVS=32  EGL_DEVICE=0                                           the rollouts' environments and the device that renders them
#   V_PRE_STEPS  PI_PRE_STEPS  PI_0_STEPS  V_K_STEPS  PI_K_STEPS    optimizer steps of each fit (required)
#   V_BATCH=32  GLOBAL_BATCH=256  MICRO_BATCH=16
set -u
W=${1:?usage: $0 <output directory>}
FRT=$(cd "$(dirname "$0")/.." && pwd)
: "${BASE:?}" "${CKPT_DIR:?}" "${DEMOS:?}" "${LIBERO:?}" "${SIM_PYTHON:?}" "${LIBERO_CONFIG:?}" "${OPENPI:?}" "${FRT_TRAIN_LIB:?}"
: "${V_PRE_STEPS:?}" "${PI_PRE_STEPS:?}" "${PI_0_STEPS:?}" "${V_K_STEPS:?}" "${PI_K_STEPS:?}"
STATS=${STATS:-$CKPT_DIR/assets/physical-intelligence/libero/norm_stats.json}
TASKS=${TASKS:-"0 7"}; K=${K:-2}; EPISODES=${EPISODES:-128}; EVAL=${EVAL:-50}; DEVICES=${DEVICES:-0,1}
DEMO_TASKS=${DEMO_TASKS:-"0 1 2 3 4 5 6 7 8 9"}
V_BATCH=${V_BATCH:-32}; GLOBAL_BATCH=${GLOBAL_BATCH:-256}; MICRO_BATCH=${MICRO_BATCH:-16}
ENVS=${ENVS:-32}; EGL_DEVICE=${EGL_DEVICE:-0}
TOK=${TOKENIZER:+--tokenizer $TOKENIZER}
mkdir -p "$W/logs"
export FRT_TRAIN_LIB

say() { echo "== $(date -u +%F\ %T) $*" | tee -a "$W/logs/stages.log"; }
# stage <name> <result file> <command...>: runs the command unless the result exists
stage() {
  local name=$1 result=$2; shift 2
  [ -e "$result" ] && { say "$name: done before"; return 0; }
  say "$name: start"
  local t0; t0=$(date +%s)
  "$@" >> "$W/logs/$name.log" 2>&1
  local rc=$?
  say "$name: rc=$rc in $(( $(date +%s) - t0 )) s"
  [ $rc = 0 ] && [ -e "$result" ] || { say "$name: FAILED (see $W/logs/$name.log)"; exit 1; }
}
sets() { local t out=; for t in "$@"; do out="$out $DEMOS/task$t"; done; echo $out; }
value() { PYTHONPATH=$FRT:$OPENPI python -u "$FRT/examples/recap_value.py" --checkpoint "$BASE" --libero "$LIBERO" $TOK --batch "$V_BATCH" "$@"; }
policy() { PYTHONPATH=$FRT python -u "$FRT/examples/recap_policy.py" --checkpoint "$BASE" --norm-stats "$STATS" --libero "$LIBERO" $TOK \
             --global-batch "$GLOBAL_BATCH" --micro-batch "$MICRO_BATCH" --devices "$DEVICES" "$@"; }
collect() { PYTHONPATH=$FRT python -u "$FRT/examples/recap_collect.py" --checkpoint-dir "$CKPT_DIR" --libero "$LIBERO" --sim-python "$SIM_PYTHON" \
              --libero-config "$LIBERO_CONFIG" --envs "$ENVS" --egl-device "$EGL_DEVICE" $TOK "$@"; }

say "tasks $TASKS, K=$K, $EPISODES episodes per iteration, evaluation on $EVAL initial states; steps V_pre $V_PRE_STEPS, pi_pre $PI_PRE_STEPS, pi_0 $PI_0_STEPS, V_k $V_K_STEPS, pi_k $PI_K_STEPS"
# 1-2: the pre-training on the demonstrations
stage v_pre "$W/v_pre.labels.npz" value --data $(sets $DEMO_TASKS) --steps "$V_PRE_STEPS" --value-out "$W/v_pre.pt" --labels-out "$W/v_pre.labels.npz" \
  --n-step 0 --positive-share 0.3 --threshold-on all --holdout-share 0.05 --json "$W/logs/v_pre.jsonl"
stage pi_pre "$W/pi_pre.bin" policy --data $(sets $DEMO_TASKS) --marks "$W/v_pre.labels.npz" --steps "$PI_PRE_STEPS" --weights-out "$W/pi_pre.bin" \
  --state "$W/pi_pre.state" --json "$W/logs/pi_pre.jsonl"
rm -rf "$W/pi_pre.state"
for T in $TASKS; do
  stage eval_pre_t$T "$W/logs/eval_pre_t$T.jsonl" collect --weights "$W/pi_pre.bin" --tasks $T --mark positive --eval-episodes "$EVAL" --json "$W/logs/eval_pre_t$T.jsonl"
  # 3-5: the task's policy from its demonstrations, every frame marked
  stage pi_t${T}_0 "$W/pi_t${T}_0.bin" policy --weights-in "$W/pi_pre.bin" --data "$DEMOS/task$T" --marks positive --steps "$PI_0_STEPS" \
    --weights-out "$W/pi_t${T}_0.bin" --state "$W/pi_t${T}_0.state" --json "$W/logs/pi_t${T}_0.jsonl"
  rm -rf "$W/pi_t${T}_0.state"
  DATA="$DEMOS/task$T"
  for k in $(seq 1 "$K"); do
    prev=$((k - 1))
    # 7: the previous policy's evaluation and its rollouts
    stage roll_t${T}_$k "$W/logs/roll_t${T}_$k.jsonl" collect --weights "$W/pi_t${T}_$prev.bin" --tasks $T --mark positive --eval-episodes "$EVAL" \
      --episodes "$EPISODES" --round $k --out "$W/roll_t${T}_$k" --json "$W/logs/roll_t${T}_$k.jsonl"
    DATA="$DATA $W/roll_t${T}_$k"
    # 8: the value function from the pre-trained one, and the marks
    stage v_t${T}_$k "$W/v_t${T}_$k.labels.npz" value --value-in "$W/v_pre.pt" --data $DATA --steps "$V_K_STEPS" --labels-out "$W/v_t${T}_$k.labels.npz" \
      --n-step 50 --positive-share 0.4 --threshold-on rollout --force-positive demonstration --json "$W/logs/v_t${T}_$k.jsonl"
    # 9: the policy from the pre-trained one
    stage pi_t${T}_$k "$W/pi_t${T}_$k.bin" policy --weights-in "$W/pi_pre.bin" --data $DATA --marks "$W/v_t${T}_$k.labels.npz" --steps "$PI_K_STEPS" \
      --weights-out "$W/pi_t${T}_$k.bin" --state "$W/pi_t${T}_$k.state" --json "$W/logs/pi_t${T}_$k.jsonl"
    rm -rf "$W/pi_t${T}_$k.state"
  done
  stage eval_t${T}_$K "$W/logs/eval_t${T}_$K.jsonl" collect --weights "$W/pi_t${T}_$K.bin" --tasks $T --mark positive --eval-episodes "$EVAL" --json "$W/logs/eval_t${T}_$K.jsonl"
done
say "done"
