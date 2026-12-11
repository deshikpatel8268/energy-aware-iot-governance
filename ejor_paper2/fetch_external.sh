#!/usr/bin/env bash
# Fetch the external benchmark data (families A and B). They are NOT modified and NOT redistributed in this archive.
set -e
cd "$(dirname "$0")"; mkdir -p external
if [ ! -d external/energy-aware-iot-governance ]; then
  git clone https://github.com/deshikpatel8268/energy-aware-iot-governance.git external/energy-aware-iot-governance
fi
# Pin the external repository to the commit used for all results in the paper (HEAD of 14 Oct 2026).
git -C external/energy-aware-iot-governance checkout --quiet 5a3aa516ba87f0d214f9ab1c3e031d26f77a7b31
echo "External repository pinned to $(git -C external/energy-aware-iot-governance rev-parse HEAD)"
echo "Expected layout:"
ls external/energy-aware-iot-governance/reproducibility/original_data/scenario_1_high_capacity | head
ls external/energy-aware-iot-governance/reproducibility/data | head
echo "Family B is also published as the IEEE DataPort benchmark, DOI 10.21227/qn4p-h407."
