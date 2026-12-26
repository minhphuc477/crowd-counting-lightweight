#!/usr/bin/env bash
# =============================================================================
# Q-Ready v3 / KURE fine-tune + PTQ diagnostic suite (Ubuntu runner)
# =============================================================================
# Runs the 5 planned fine-tunes (80 epochs, lr=1.5e-4 -> min_lr=3e-5,
# backbone_lr_scale=1.0, lambda_anchor=0.5, batch_size=8):
#
#   v3   : QNRF MV4 225K, JHU MV4 225K, JHU ResNet18 11M
#   kure : QNRF MV4 225K, JHU MV4 225K (control)
#
# Then probes every run's `last.pt`:
#   - probe_incoherence_ptq.py --bits-list W8A8,W4A8,W4A4
#   - probe_quant_anatomy.py (outlier ratios + leave-one-in sensitivity)
#
# Usage:
#   bash scripts/diagnostics/run_qready_v3_suite.sh [all|train|probe] [run ...]
#
#   STAGE defaults to "all". Optional run names select a subset, e.g.:
#     bash scripts/diagnostics/run_qready_v3_suite.sh train qnrf_mv4_v3
#     bash scripts/diagnostics/run_qready_v3_suite.sh probe jhu_resnet18_v3
#
# Override paths (defaults assume you run from the repo root):
#   QNRF_BASE_CKPT       base FP32 checkpoint for QNRF MV4 225K
#   JHU_MV4_BASE_CKPT    base FP32 checkpoint for JHU MV4 225K
#   JHU_R18_BASE_CKPT    base FP32 checkpoint for JHU ResNet18 11M
#   QNRF_CALIB_MANIFEST  default data/qnrf_train.jsonl
#   QNRF_TEST_MANIFEST   default data/qnrf_test.jsonl
#   JHU_CALIB_MANIFEST   default data/jhu_train.jsonl
#   JHU_TEST_MANIFEST    default data/jhu_test.jsonl
#   OUT_ROOT             default runs_qready_v3
#   PYTHON               default .venv/bin/python if present, else python
#
# Base checkpoints, if not explicitly set, are auto-detected (in order:
# best_val_mae.pt, last.pt, best_model.pt) inside the resolved config's
# output_dir. Override the *_BASE_CKPT vars if your checkpoints live elsewhere.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT}"

PYTHON="${PYTHON:-}"
if [[ -z "${PYTHON}" ]]; then
  if [[ -x "${ROOT}/.venv/bin/python" ]]; then
    PYTHON="${ROOT}/.venv/bin/python"
  else
    PYTHON="python"
  fi
fi

QNRF_CFG="${QNRF_CFG:-configs/benchmarks/gate0_rf/gate0_qnrf_s100_os16_plainfpn_225k.yaml}"
JHU_MV4_CFG="${JHU_MV4_CFG:-configs/benchmarks/gate0_rf/gate0_jhu_s100_os16_plainfpn_225k.yaml}"
JHU_R18_CFG="${JHU_R18_CFG:-configs/benchmarks/dsimr_matrix/m3_plug_and_play/m3_jhu_resnet18_std_s42.yaml}"

QNRF_CALIB_MANIFEST="${QNRF_CALIB_MANIFEST:-data/qnrf_train.jsonl}"
QNRF_TEST_MANIFEST="${QNRF_TEST_MANIFEST:-data/qnrf_test.jsonl}"
JHU_CALIB_MANIFEST="${JHU_CALIB_MANIFEST:-data/jhu_train.jsonl}"
JHU_TEST_MANIFEST="${JHU_TEST_MANIFEST:-data/jhu_test.jsonl}"

OUT_ROOT="${OUT_ROOT:-runs_qready_v3}"

# Fine-tune hyperparameters (planned values from the v3 protocol).
EPOCHS="${EPOCHS:-80}"
LR="${LR:-1.5e-4}"
MIN_LR="${MIN_LR:-3e-5}"
BACKBONE_LR_SCALE="${BACKBONE_LR_SCALE:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
WORKERS="${WORKERS:-4}"
EVAL_EVERY="${EVAL_EVERY:-5}"
SEED="${SEED:-42}"
LAMBDA_ANCHOR="${LAMBDA_ANCHOR:-0.5}"
LAMBDA_W="${LAMBDA_W:-2.0}"
LAMBDA_A="${LAMBDA_A:-2.0}"
TAU_W="${TAU_W:-2.6}"
TAU_A="${TAU_A:-2.8}"
LAMBDA_KURE="${LAMBDA_KURE:-1.0}"
TARGET_KURT="${TARGET_KURT:-1.8}"

# Diagnostic probe settings.
MAX_SIZE="${MAX_SIZE:-2048}"
PROBE_BITS="${PROBE_BITS:-W8A8,W4A8,W4A4}"
PROBE_ITERS="${PROBE_ITERS:-400}"
PROBE_CALIB_SAMPLES="${PROBE_CALIB_SAMPLES:-128}"
PROBE_CALIB_BS="${PROBE_CALIB_BS:-8}"
PROBE_CALIB_CROP="${PROBE_CALIB_CROP:-512}"
ANATOMY_CALIB_SAMPLES="${ANATOMY_CALIB_SAMPLES:-64}"
ANATOMY_CALIB_BS="${ANATOMY_CALIB_BS:-8}"
ANATOMY_EVAL_LIMIT="${ANATOMY_EVAL_LIMIT:-200}"

ALL_RUNS=(qnrf_mv4_v3 jhu_mv4_v3 jhu_resnet18_v3 qnrf_mv4_kure jhu_mv4_kure)
STAGE="${1:-all}"
if [[ $# -gt 0 ]]; then
  shift
fi
if [[ $# -gt 0 ]]; then
  RUNS=("$@")
else
  RUNS=("${ALL_RUNS[@]}")
fi

pick_ckpt() {
  local label="$1" dir="$2" cand
  for cand in best_val_mae.pt last.pt best_model.pt; do
    if [[ -f "${dir}/${cand}" ]]; then
      printf '%s\n' "${dir}/${cand}"
      return 0
    fi
  done
  echo "ERROR: no base checkpoint found for ${label} in '${dir}'." >&2
  echo "       Set its *_BASE_CKPT env var (see header)." >&2
  return 1
}

require_file() {
  local label="$1" path="$2"
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: ${label} not found: ${path}" >&2
    exit 1
  fi
}

QNRF_BASE_CKPT="${QNRF_BASE_CKPT:-}"
JHU_MV4_BASE_CKPT="${JHU_MV4_BASE_CKPT:-}"
JHU_R18_BASE_CKPT="${JHU_R18_BASE_CKPT:-}"

print_cmd() {
  printf '  '
  printf '%q ' "$@"
  printf '\n'
}

needs_train() {
  [[ "${STAGE}" == "all" || "${STAGE}" == "train" ]]
}
needs_probe() {
  [[ "${STAGE}" == "all" || "${STAGE}" == "probe" ]]
}

case "${STAGE}" in
  all|train|probe) ;;
  *)
    echo "ERROR: unknown STAGE '${STAGE}' (expected: all, train, or probe)." >&2
    exit 2
    ;;
esac

if needs_train; then
  if [[ -z "${QNRF_BASE_CKPT}" ]]; then
    QNRF_BASE_CKPT="$(pick_ckpt "QNRF MV4" "runs_fixed/benchmarks/gate0_rf/gate0_qnrf_s100_os16_plainfpn_225k")"
  fi
  if [[ -z "${JHU_MV4_BASE_CKPT}" ]]; then
    JHU_MV4_BASE_CKPT="$(pick_ckpt "JHU MV4" "runs_fixed/benchmarks/gate0_rf/gate0_jhu_s100_os16_plainfpn_225k")"
  fi
  if [[ -z "${JHU_R18_BASE_CKPT}" ]]; then
    JHU_R18_BASE_CKPT="$(pick_ckpt "JHU ResNet18" "runs_fixed/benchmarks/dsimr_matrix/m3_plug_and_play/m3_jhu_resnet18_std_s42")"
  fi
  require_file "QNRF config" "${QNRF_CFG}"
  require_file "JHU MV4 config" "${JHU_MV4_CFG}"
  require_file "JHU ResNet18 config" "${JHU_R18_CFG}"
  require_file "QNRF base checkpoint" "${QNRF_BASE_CKPT}"
  require_file "JHU MV4 base checkpoint" "${JHU_MV4_BASE_CKPT}"
  require_file "JHU ResNet18 base checkpoint" "${JHU_R18_BASE_CKPT}"
fi

if needs_probe; then
  require_file "QNRF config" "${QNRF_CFG}"
  require_file "JHU MV4 config" "${JHU_MV4_CFG}"
  require_file "JHU ResNet18 config" "${JHU_R18_CFG}"
  require_file "QNRF calib manifest" "${QNRF_CALIB_MANIFEST}"
  require_file "QNRF test manifest" "${QNRF_TEST_MANIFEST}"
  require_file "JHU calib manifest" "${JHU_CALIB_MANIFEST}"
  require_file "JHU test manifest" "${JHU_TEST_MANIFEST}"
fi

echo "======================================================================"
echo "Q-Ready v3 / KURE suite"
echo "  repo      : ${ROOT}"
echo "  python    : ${PYTHON}"
echo "  stage     : ${STAGE}"
echo "  runs      : ${RUNS[*]}"
echo "  out root  : ${OUT_ROOT}"
if needs_train; then
  echo "  train     : epochs=${EPOCHS} lr=${LR} min_lr=${MIN_LR} backbone_scale=${BACKBONE_LR_SCALE} bs=${BATCH_SIZE} anchor=${LAMBDA_ANCHOR}"
  echo "  v3        : lambda_w=${LAMBDA_W} lambda_a=${LAMBDA_A} tau_w=${TAU_W} tau_a=${TAU_A}"
  echo "  kure      : lambda_kure=${LAMBDA_KURE} target_kurt=${TARGET_KURT}"
  echo "  QNRF ckpt : ${QNRF_BASE_CKPT}"
  echo "  JHU ckpt  : ${JHU_MV4_BASE_CKPT}"
  echo "  R18 ckpt  : ${JHU_R18_BASE_CKPT}"
fi
if needs_probe; then
  echo "  ptq bits  : ${PROBE_BITS} (iters=${PROBE_ITERS}, calib=${PROBE_CALIB_SAMPLES}x${PROBE_CALIB_CROP})"
  echo "  anatomy   : calib=${ANATOMY_CALIB_SAMPLES} eval_limit=${ANATOMY_EVAL_LIMIT}"
fi
echo "======================================================================"

finetune() {
  local name="$1" variant="$2" cfg="$3" ckpt="$4"
  local out_dir="${OUT_ROOT}/${name}"
  local log="${out_dir}/train.log"
  mkdir -p "${out_dir}"

  local cmd=(
    "${PYTHON}" scripts/diagnostics/finetune_qready.py
    --config "${cfg}"
    --checkpoint "${ckpt}"
    --output-dir "${out_dir}"
    --loss "${variant}"
    --epochs "${EPOCHS}"
    --lr "${LR}"
    --min-lr "${MIN_LR}"
    --backbone-lr-scale "${BACKBONE_LR_SCALE}"
    --batch-size "${BATCH_SIZE}"
    --workers "${WORKERS}"
    --eval-every "${EVAL_EVERY}"
    --lambda-anchor "${LAMBDA_ANCHOR}"
    --seed "${SEED}"
  )
  if [[ "${variant}" == "v3" ]]; then
    cmd+=(--lambda-w "${LAMBDA_W}" --lambda-a "${LAMBDA_A}" --tau-w "${TAU_W}" --tau-a "${TAU_A}")
  elif [[ "${variant}" == "kure" ]]; then
    cmd+=(--lambda-kure "${LAMBDA_KURE}" --target-kurt "${TARGET_KURT}")
  fi

  echo ""
  echo ">>> [${name}] fine-tune (${variant}) -> ${out_dir}"
  print_cmd "${cmd[@]}"
  "${cmd[@]}" 2>&1 | tee "${log}"
}

probe_ptq() {
  local name="$1" cfg="$2" ckpt="$3" calib="$4" test="$5"
  local probe_dir="${OUT_ROOT}/probes"
  local json="${probe_dir}/incoherence_${name}.json"
  local log="${probe_dir}/incoherence_${name}.log"
  mkdir -p "${probe_dir}"

  local cmd=(
    "${PYTHON}" scripts/diagnostics/probe_incoherence_ptq.py
    --config "${cfg}"
    --checkpoint "${ckpt}"
    --calib-manifest "${calib}"
    --test-manifest "${test}"
    --calib-samples "${PROBE_CALIB_SAMPLES}"
    --calib-bs "${PROBE_CALIB_BS}"
    --calib-crop "${PROBE_CALIB_CROP}"
    --max-size "${MAX_SIZE}"
    --bits-list "${PROBE_BITS}"
    --iters "${PROBE_ITERS}"
    --seed "${SEED}"
    --output-json "${json}"
  )

  echo ""
  echo ">>> [${name}] PTQ incoherence (${PROBE_BITS}) -> ${json}"
  print_cmd "${cmd[@]}"
  "${cmd[@]}" 2>&1 | tee "${log}"
}

probe_anatomy() {
  local name="$1" cfg="$2" ckpt="$3" calib="$4" test="$5"
  local probe_dir="${OUT_ROOT}/probes"
  local json="${probe_dir}/anatomy_${name}.json"
  local log="${probe_dir}/anatomy_${name}.log"
  mkdir -p "${probe_dir}"

  local cmd=(
    "${PYTHON}" scripts/diagnostics/probe_quant_anatomy.py
    --config "${cfg}"
    --checkpoint "${ckpt}"
    --calib-manifest "${calib}"
    --test-manifest "${test}"
    --calib-samples "${ANATOMY_CALIB_SAMPLES}"
    --calib-bs "${ANATOMY_CALIB_BS}"
    --calib-crop "${PROBE_CALIB_CROP}"
    --max-size "${MAX_SIZE}"
    --eval-limit "${ANATOMY_EVAL_LIMIT}"
    --seed "${SEED}"
    --output-json "${json}"
  )

  echo ""
  echo ">>> [${name}] quantization anatomy -> ${json}"
  print_cmd "${cmd[@]}"
  "${cmd[@]}" 2>&1 | tee "${log}"
}

train_one() {
  local name="$1"
  case "${name}" in
    qnrf_mv4_v3)      finetune "${name}" v3   "${QNRF_CFG}"    "${QNRF_BASE_CKPT}" ;;
    jhu_mv4_v3)       finetune "${name}" v3   "${JHU_MV4_CFG}" "${JHU_MV4_BASE_CKPT}" ;;
    jhu_resnet18_v3)  finetune "${name}" v3   "${JHU_R18_CFG}" "${JHU_R18_BASE_CKPT}" ;;
    qnrf_mv4_kure)    finetune "${name}" kure "${QNRF_CFG}"    "${QNRF_BASE_CKPT}" ;;
    jhu_mv4_kure)     finetune "${name}" kure "${JHU_MV4_CFG}" "${JHU_MV4_BASE_CKPT}" ;;
    *)
      echo "ERROR: unknown run '${name}'. Valid runs: ${ALL_RUNS[*]}" >&2
      exit 2
      ;;
  esac
}

probe_one() {
  local name="$1" cfg calib test ckpt
  case "${name}" in
    qnrf_mv4_v3|qnrf_mv4_kure)
      cfg="${QNRF_CFG}"; calib="${QNRF_CALIB_MANIFEST}"; test="${QNRF_TEST_MANIFEST}" ;;
    jhu_mv4_v3|jhu_mv4_kure)
      cfg="${JHU_MV4_CFG}"; calib="${JHU_CALIB_MANIFEST}"; test="${JHU_TEST_MANIFEST}" ;;
    jhu_resnet18_v3)
      cfg="${JHU_R18_CFG}"; calib="${JHU_CALIB_MANIFEST}"; test="${JHU_TEST_MANIFEST}" ;;
    *)
      echo "ERROR: unknown run '${name}'. Valid runs: ${ALL_RUNS[*]}" >&2
      exit 2
      ;;
  esac
  ckpt="${OUT_ROOT}/${name}/last.pt"
  require_file "trained checkpoint (run train stage first?)" "${ckpt}"
  probe_ptq "${name}" "${cfg}" "${ckpt}" "${calib}" "${test}"
  probe_anatomy "${name}" "${cfg}" "${ckpt}" "${calib}" "${test}"
}

for name in "${RUNS[@]}"; do
  if needs_train; then
    train_one "${name}"
  fi
  if needs_probe; then
    probe_one "${name}"
  fi
done

echo ""
echo "All requested stages complete. Outputs under: ${OUT_ROOT}"
