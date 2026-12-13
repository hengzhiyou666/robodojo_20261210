#!/usr/bin/env bash
# XPolicyLab eval.sh passes ten fields. Only hardware and transport settings
# are necessary on the policy side. Task, checkpoint label and seed stay out.
set -euo pipefail
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl="$(cd "$policy_dir/../.." && pwd)"
python_bin="$8/bin/python"
if [[ ! -x "$python_bin" ]]; then
    printf 'RGB policy Python not found: %s\n' "$python_bin" >&2
    exit 1
fi
exec env \
    PYTHONPATH="$xpl/..:$xpl${RGB_POLICY_EXTRA_FOLDERS:+:$RGB_POLICY_EXTRA_FOLDERS}${PYTHONPATH:+:$PYTHONPATH}" \
    PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" \
    CUDA_VISIBLE_DEVICES="$7" \
    "$python_bin" -B -u "$xpl/setup_policy_server.py" \
        --config_path "$policy_dir/deploy.yml" --port "$9" --host "${10:-localhost}" \
        --overrides policy_name="$(basename "$policy_dir")" env_cfg_type="$4" action_type="$5"
