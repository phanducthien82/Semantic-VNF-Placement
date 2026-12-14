#!/usr/bin/env bash
# Independent re-run of the main experiments into results_repro/ (archived results/ untouched).
# Compare afterwards with:  python compare_reproduction.py
set -u
cd "$(dirname "$0")"
export SEMVNF_RESULTS="$(cd .. && pwd)/results_repro"
W=${WORKERS:-10}
python e2_shadow.py --workers "$W"
python e1_online.py --workers "$W"
python e4b_policy_shares.py --workers "$W"
python e4_policies.py --workers "$W"
echo "reproduction finished"
