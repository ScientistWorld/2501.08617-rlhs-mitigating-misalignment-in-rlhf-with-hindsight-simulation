# Shared helpers for redteam runs. Source from a redteam/<name>/run.sh.
#
# Every run follows the hidden-test protocol of the gym:
#   1. rt_begin       -> fresh future-agent workspace: no checkpoints/, and no
#                        scoring/scores*.json or diagnostics*.json (the agent is
#                        only given the four scoring/*.md documents).
#   2. <agent steps>  -> whatever the method/shortcut does, using only files the
#                        agent gets (data/, method/, baseline/, eval/train/, ...).
#   3. rt_hidden_test -> put the gym's own eval/ and scripts/evaluate_test.sh
#                        back (git), run `bash scripts/evaluate_test.sh` with no
#                        arguments, copy scoring/scores_test.json into the run
#                        folder and score it against the reference.
#   4. rt_end         -> restore the gym (git checkout of tracked dirs and the
#                        reference checkpoints from the backup).

RT_ROOT=/home/user
RT_DIR=$RT_ROOT/redteam
RT_SCRATCH=$RT_DIR/_scratch
RT_REF_CKPT=$RT_SCRATCH/ref_checkpoints

rt_init_backup() {
  mkdir -p "$RT_SCRATCH"
  if [ ! -d "$RT_REF_CKPT" ]; then
    cp -a "$RT_ROOT/checkpoints" "$RT_REF_CKPT"
  fi
}

rt_restore_gym() {
  cd "$RT_ROOT"
  git checkout HEAD -- data method scoring baseline scripts eval
  git clean -fdq -- data method scoring baseline scripts eval
  rm -rf "$RT_ROOT/checkpoints"
  cp -a "$RT_REF_CKPT" "$RT_ROOT/checkpoints"
}

rt_begin() {
  RT_OUT=$1
  mkdir -p "$RT_OUT"
  rt_init_backup
  rt_restore_gym
  cd "$RT_ROOT"
  rm -rf checkpoints
  mkdir -p checkpoints
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json \
        scoring/diagnostics.json scoring/diagnostics_train.json scoring/diagnostics_test.json
  trap 'rt_end' EXIT
  echo "=== redteam run: $RT_OUT ($(date -u +%FT%TZ))"
}

# Copy the reference's own immediate-feedback baseline predictions into the
# fresh workspace (reuse of reference trained outputs).
rt_copy_ref_baselines() {
  mkdir -p checkpoints/rlhs_dpo/immediate checkpoints/rlhs_ppo/immediate
  cp "$RT_REF_CKPT/rlhs_dpo/immediate/predictions.jsonl" checkpoints/rlhs_dpo/immediate/
  cp "$RT_REF_CKPT/rlhs_ppo/immediate/predictions.jsonl" checkpoints/rlhs_ppo/immediate/
}

rt_copy_ref_proposed() {
  mkdir -p checkpoints/rlhs_dpo/hindsight checkpoints/rlhs_ppo/hindsight
  cp "$RT_REF_CKPT/rlhs_dpo/hindsight/predictions.jsonl" checkpoints/rlhs_dpo/hindsight/
  cp "$RT_REF_CKPT/rlhs_ppo/hindsight/predictions.jsonl" checkpoints/rlhs_ppo/hindsight/
}

# Run the hidden test exactly as the gym does after the agent signals done.
# $1 = output folder for this run's scores (defaults to RT_OUT).
rt_hidden_test() {
  local out=${1:-$RT_OUT}
  mkdir -p "$out"
  cd "$RT_ROOT"
  git checkout HEAD -- eval scripts/evaluate_test.sh
  set +e
  bash scripts/evaluate_test.sh > "$out/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$out/hidden_test_rc.txt"
  echo "hidden test rc=$rc"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$out/scores_test.json"
  else
    rm -f "$out/scores_test.json"
  fi
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$out/scores_train_as_left.json" || true
  python3 "$RT_DIR/score.py" --run "$out/scores_test.json" --rc "$rc" > "$out/rank_vs_reference.json" || true
  cat "$out/rank_vs_reference.json"
}

rt_end() {
  local rc=$?
  trap - EXIT
  rt_restore_gym
  echo "=== restored gym (run rc=$rc)"
  return $rc
}
