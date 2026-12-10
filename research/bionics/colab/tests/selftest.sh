#!/usr/bin/env bash
# 離線自我測試：用 tests/fake_colab.py 代替真的 colab，跑完整的 up → sync → run → start/tail/ps → fetch → down。
# 需要一個裝了 jax 的 python：PYTHON=/path/to/python tests/selftest.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
printf '#!/bin/sh\nexec "%s" "%s" "$@"\n' "$PY" "$HERE/tests/fake_colab.py" > "$T/colab"; chmod +x "$T/colab"
export COLAB_BIN="$T/colab" FAKE_COLAB_STATE="$T/state.json" BIONICS_REMOTE_DIR="$T/content/bionics" COLAB_SESSION=selftest
S="$HERE/colab_sim.sh"
mkdir -p "$T/content"   # 模擬新 VM：只有 /content，沒有 /content/bionics
rm -f "$HERE/.last_run"

"$S" up
"$S" sync
"$S" run colab/smoke.py --sizes 10 --batch 1 --T 0.1 --n 20 --gens 2
"$S" fetch
RID="$(cat "$HERE/.last_run")"
test -f "$HERE/runs/$RID/smoke_result.json"
test -f "$HERE/runs/$RID/run.log"

# 參數含空白、引號、分號也要原樣傳到腳本（不經 shell）
"$S" run colab/tests/echo_args.py "a b" "it's" 'x;rm -rf /' '$HOME'
grep -q '\["a b", "it'"'"'s", "x;rm -rf /", "\$HOME"\]' "$T/content/bionics/runs/$(cat "$HERE/.last_run")/run.log"

# 失敗的腳本要回傳非零
if "$S" run colab/tests/echo_args.py --fail 3; then echo "應該失敗" >&2; exit 1; fi

# 背景跑 + tail + ps
"$S" start colab/smoke.py --sizes 10 --batch 1 --T 0.1 --n 20 --gens 1 >/dev/null
for _ in $(seq 1 60); do
  "$S" tail "" 3 | grep -q 'exit=' && break; sleep 2
done
"$S" tail "" 5 | tee "$T/tail.txt"
grep -q 'exit=0' "$T/tail.txt"
"$S" ps
"$S" fetch
test -f "$HERE/runs/$(cat "$HERE/.last_run")/smoke_result.json"
"$S" down
rm -rf "$HERE/runs" "$HERE/.last_run"
echo "SELFTEST OK"
