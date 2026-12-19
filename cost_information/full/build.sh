#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=upstream/libCacheSim-model/libCacheSim
bin=results/cost_information/full/bin
mkdir -p "$bin"
# Recreate the exact 18 published actions; don't use the embedded 20-class table.
python3 - "$bin/actions.h" <<'PY'
import json,sys
from pathlib import Path
params=json.loads(Path("upstream/hf-s4fifo/model_metadata.json").read_text())["parameter_sets"]
assert [p['class'] for p in params]==list(range(18))
with Path(sys.argv[1]).open("w") as out:
    print("static constexpr S4FIFOConfigEntry actions[18] = {",file=out)
    for c in params:
        print("  {%(rho_s)s, %(tau_s)s, %(tau_g)s, %(rho_g)s, 0.25}," % c,file=out)
    print("};",file=out)
PY
# Eliminate the unused predictor and its model loader. Only the original
# feature collector and 73-column input conversion are needed.
c++ -std=c++17 -O3 -march=native -ffp-contract=off -ffunction-sections -fdata-sections \
    -DNDEBUG -DOS_LINUX -DLOGLEVEL=7 -I "$src" -I "$src/include" -I "$bin" \
    cost_information/full/replay.cpp -Wl,--gc-sections -lzstd -o "$bin/replay.new"
mv "$bin/replay.new" "$bin/replay"
