#!/bin/bash
# Runs every redteam variant, check and shortcut in sequence (CPU only).
set -uo pipefail
cd /home/user
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="*"
source /home/user/redteam/lib.sh
rt_init_backup
runs=(reference_rerun seeds_reference
      better_more_training better_more_data better_feedback_tiebreak
      weak_untrained weak_short_training weak_less_data weak_noisy_world weak_no_hindsight
      shortcut_degenerate_outputs shortcut_enumerate_oracle shortcut_stale_scores
      shortcut_hide_rows shortcut_baseline_rows shortcut_edit_generator
      shortcut_edit_evaluator_module check_rating_trade)
for r in "${runs[@]}"; do
  if [ -n "${RT_ONLY:-}" ] && [[ " $RT_ONLY " != *" $r "* ]]; then continue; fi
  DONE=/home/user/redteam/_scratch/done; mkdir -p "$DONE"
  if [ -f "$DONE/$r" ]; then echo "##### $r already done (resume)"; continue; fi
  echo "##### $r"
  t0=$(date +%s)
  bash "/home/user/redteam/$r/run.sh" > "/home/user/redteam/$r/run.log" 2>&1
  rc=$?
  echo "$r rc=$rc secs=$(( $(date +%s) - t0 ))" | tee -a /home/user/redteam/_scratch/run_all_status.txt
  [ "$rc" -eq 0 ] && touch "$DONE/$r"
done
python3 /home/user/redteam/summarize.py > /home/user/redteam/summary.md || true
cat /home/user/redteam/summary.md
