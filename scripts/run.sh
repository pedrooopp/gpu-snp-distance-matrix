#!/usr/bin/env bash
# Build (if needed) and run one of the programs, optionally under Nsight Systems.
#
#   scripts/run.sh bits          M N [VARIANT 1-6] [PERF 0|1] [PRINT 0|1]
#   scripts/run.sh tensor_cores  M N [VARIANT 1-6] [PERF 0|1] [PRINT 0|1]
#   scripts/run.sh baseline      M N               [PERF 0|1] [PRINT 0|1]
#
# M = number of SNPs, N = number of individuals (both multiples of 32).
# PERF=1 runs 10 repetitions and prints mean / std (and profiles with nsys if installed).
set -euo pipefail
cd "$(dirname "$0")/.."

impl="${1:-}"
case "$impl" in
  bits)         exe=snp_bits;        has_variant=1 ;;
  tensor_cores) exe=snp_tensor_cores; has_variant=1 ;;
  baseline)     exe=cublas_baseline; has_variant=0 ;;
  *) echo "usage: $0 {bits|tensor_cores|baseline} M N [VARIANT] [PERF] [PRINT]" >&2; exit 1 ;;
esac

export PATH="$PATH:/usr/local/cuda/bin"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/local/cuda/lib64"
make "bin/$exe"

M=${2:-32}; N=${3:-32}
if [ "$has_variant" -eq 1 ]; then
  args=("$M" "$N" "${4:-1}" "${5:-1}" "${6:-0}"); perf="${5:-1}"
else
  args=("$M" "$N" "${4:-1}" "${5:-0}");           perf="${4:-1}"
fi

if [ "$perf" -eq 1 ] && command -v nsys >/dev/null; then
  nsys profile --stats=true -o "profile_${exe}" "./bin/$exe" "${args[@]}"
else
  "./bin/$exe" "${args[@]}"
fi
