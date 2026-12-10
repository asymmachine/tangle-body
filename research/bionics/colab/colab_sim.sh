#!/usr/bin/env bash
# 用官方 Google Colab CLI（`colab`，PyPI: google-colab-cli）在 Colab GPU 上無介面地跑仿生模擬。
# 說明見同目錄 README.md。相容 macOS 內建 bash 3.2。
#
#   colab_sim.sh setup                     檢查 CLI、觸發第一次 Google 授權
#   colab_sim.sh up                        開（或沿用）名為 $COLAB_SESSION 的 GPU 執行階段
#   colab_sim.sh sync                      把 research/bionics/{sim,colab} 的程式碼送上 VM
#   colab_sim.sh run   SCRIPT [ARGS...]    前台跑，輸出即時串流（SCRIPT 相對 research/bionics/，如 sim/tangle_sim2.py）
#   colab_sim.sh start SCRIPT [ARGS...]    背景跑，馬上返回 run id
#   colab_sim.sh tail  [RUN_ID] [N]        看背景 run 的最後 N 行（預設最新一個、30 行）
#   colab_sim.sh ps                        列出 VM 上所有 run
#   colab_sim.sh fetch [RUN_ID]            把 run 目錄（log + 輸出檔）拉回 research/bionics/colab/runs/<id>/
#   colab_sim.sh smoke                     up + sync + run colab/smoke.py + fetch：一鍵驗證整條流程
#   colab_sim.sh status | down             查看 / 釋放執行階段（用完記得 down，免費額度按時間算）
#
# 環境變數：COLAB_SESSION（預設 bionics）、COLAB_GPU（預設 T4；cpu = 不要 GPU；L4/A100/H100 需 Pro）
#           COLAB_AUTH（空 = oauth2；adc = 用 gcloud ADC）、COLAB_BIN（預設 colab）、COLAB_IDLE_TIMEOUT（run 無輸出多久算卡死，秒，預設 0 = 不限）
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIONICS="$(cd "$HERE/.." && pwd)"
SESSION="${COLAB_SESSION:-bionics}"
GPU="${COLAB_GPU:-T4}"
COLAB_EXE="${COLAB_BIN:-colab}"
COLAB=("$COLAB_EXE")
[ -z "${COLAB_AUTH:-}" ] || COLAB+=("--auth=$COLAB_AUTH")
REMOTE_DIR="${BIONICS_REMOTE_DIR:-/content/bionics}"
IDLE="${COLAB_IDLE_TIMEOUT:-0}"
RUNNER="$HERE/remote_runner.py"

die() { echo "[colab_sim] $*" >&2; exit 1; }
log() { echo "[colab_sim] $*" >&2; }

need_cli() {
  command -v "$COLAB_EXE" >/dev/null 2>&1 || die "找不到 '$COLAB_EXE'。先安裝：uv tool install google-colab-cli（見 README.md）"
}

# remote OP [KEY=VALUE ...] -- 在 VM 上跑 remote_runner.py 的某個操作
remote() {
  local op="$1"; shift
  local envs=(--env "BIONICS_OP=$op" --env "BIONICS_REMOTE_DIR=$REMOTE_DIR")
  local kv
  for kv in "$@"; do envs+=(--env "$kv"); done
  "${COLAB[@]}" exec -s "$SESSION" --timeout "$IDLE" -f "$RUNNER" "${envs[@]}"
}

# 把 ARGS 轉成 BIONICS_ARGC / BIONICS_ARG_i，避免任何 shell 拼接
args_env() {
  local i=0 a
  ARGS_ENV=()
  for a in "$@"; do ARGS_ENV+=("BIONICS_ARG_$i=$a"); i=$((i + 1)); done
  ARGS_ENV+=("BIONICS_ARGC=$i")
}

new_id() { echo "$(date -u +%Y%m%d-%H%M%S)-$(od -An -N2 -tx1 /dev/urandom | tr -d ' \n')"; }

session_alive() { "${COLAB[@]}" status -s "$SESSION" >/dev/null 2>&1; }

cmd_setup() {
  need_cli
  "${COLAB[@]}" version
  log "接下來會檢查授權。第一次會印出一個 Google 登入網址：用開了 Colab 的那個帳號登入，把頁面上的授權碼貼回這裡。"
  "${COLAB[@]}" sessions
  log "授權完成（token 存在作業系統的 keychain，不在倉庫裡）。"
}

cmd_up() {
  need_cli
  if session_alive; then log "沿用現有執行階段 '$SESSION'"; return 0; fi
  if [ "$GPU" = "cpu" ] || [ "$GPU" = "CPU" ]; then
    "${COLAB[@]}" new -s "$SESSION"
  else
    "${COLAB[@]}" new -s "$SESSION" --gpu "$GPU"
  fi
}

cmd_sync() {
  need_cli
  local tmp; tmp="$(mktemp -d)"
  # 只送程式碼：*.py 與 requirements；結果、npz、runs/ 都不送
  (cd "$BIONICS" && COPYFILE_DISABLE=1 tar -czf "$tmp/bundle.tgz" \
      $(cd "$BIONICS" && ls sim/*.py colab/*.py colab/tests/*.py colab/requirements-colab.txt 2>/dev/null))
  # Jupyter contents API 不會自動建父目錄，新 VM 上還沒有 $REMOTE_DIR，所以先放到它的上一層（/content 一定存在）
  local bundle; bundle="$(dirname "$REMOTE_DIR")/bionics_bundle.tgz"
  "${COLAB[@]}" upload -s "$SESSION" "$tmp/bundle.tgz" "$bundle" >/dev/null
  rm -rf "$tmp"
  remote extract "BIONICS_BUNDLE=$bundle"
  if [ -s "$HERE/requirements-colab.txt" ] && grep -qvE '^[[:space:]]*(#|$)' "$HERE/requirements-colab.txt"; then
    "${COLAB[@]}" install -s "$SESSION" -r "$HERE/requirements-colab.txt"
  fi
}

cmd_run() {
  [ $# -ge 1 ] || die "用法：colab_sim.sh run SCRIPT [ARGS...]"
  need_cli
  local script="$1"; shift
  args_env "$@"
  local rid; rid="$(new_id)"
  echo "$rid" > "$HERE/.last_run"
  remote run "BIONICS_RUN_ID=$rid" "BIONICS_SCRIPT=$script" "${ARGS_ENV[@]}"
}

cmd_start() {
  [ $# -ge 1 ] || die "用法：colab_sim.sh start SCRIPT [ARGS...]"
  need_cli
  local script="$1"; shift
  args_env "$@"
  local rid; rid="$(new_id)"
  echo "$rid" > "$HERE/.last_run"
  remote start "BIONICS_RUN_ID=$rid" "BIONICS_SCRIPT=$script" "${ARGS_ENV[@]}"
  echo "$rid"
}

last_run() { [ -f "$HERE/.last_run" ] && cat "$HERE/.last_run" || true; }

cmd_tail() {
  need_cli
  local rid="${1:-}"; [ -n "$rid" ] || rid="$(last_run)"
  remote tail "BIONICS_RUN_ID=$rid" "BIONICS_TAIL_N=${2:-30}"
}
cmd_ps()   { need_cli; remote ps; }

cmd_fetch() {
  need_cli
  local rid="${1:-}"
  [ -n "$rid" ] || rid="$(last_run)"
  local out; out="$(remote pack "BIONICS_RUN_ID=$rid")"
  local path; path="$(printf '%s\n' "$out" | sed -n 's/^BIONICS_PACK=//p' | tail -1)"
  [ -n "$path" ] || die "打包失敗：$out"
  rid="$(basename "$path" .tgz)"
  mkdir -p "$HERE/runs"
  local tmp; tmp="$(mktemp -d)"
  "${COLAB[@]}" download -s "$SESSION" "$path" "$tmp/run.tgz" >/dev/null
  tar -xzf "$tmp/run.tgz" -C "$HERE/runs"
  rm -rf "$tmp"
  log "已下載到 $HERE/runs/$rid/"
  ls -la "$HERE/runs/$rid" >&2
}

cmd_smoke() {
  cmd_up
  cmd_sync
  cmd_run colab/smoke.py "$@"
  cmd_fetch
  local j="$HERE/runs/$(cat "$HERE/.last_run")/smoke_result.json"
  [ -f "$j" ] && log "結果：$j"
}

cmd_status() { need_cli; "${COLAB[@]}" sessions; session_alive && "${COLAB[@]}" status -s "$SESSION" || true; }
cmd_down()   { need_cli; "${COLAB[@]}" stop -s "$SESSION"; }

sub="${1:-help}"; [ $# -gt 0 ] && shift
case "$sub" in
  setup|up|sync|run|start|tail|ps|fetch|smoke|status|down) "cmd_$sub" "$@" ;;
  help|-h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) die "未知子指令 '$sub'（colab_sim.sh help）" ;;
esac
