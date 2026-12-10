# Colab CLI：不開瀏覽器，從終端機在 Colab GPU 上跑仿生模擬

這個目錄把 Google 官方的 **Colab CLI**（指令 `colab`，PyPI 套件 `google-colab-cli`，原始碼在
[googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli)）包成一個小工具 `colab_sim.sh`，
用來在 Colab 的 T4（或 L4 / A100 / H100）上跑 `research/bionics/sim/` 的纏繞體模擬，
取代之前「在 Chrome 裡用 JS 改 notebook cell、按執行鈕、輪詢輸出」那條很脆弱的路。

```
本機（Mac）                                   Colab VM（T4）
colab_sim.sh up      ── colab new --gpu T4 ──▶ 配一台 GPU 執行階段
colab_sim.sh sync    ── colab upload ───────▶ /content/bionics/code/{sim,colab}
colab_sim.sh run …   ── colab exec ─────────▶ /content/bionics/runs/<id>/  （輸出即時串流回來）
colab_sim.sh fetch   ◀─ colab download ────── runs/<id>.tgz → research/bionics/colab/runs/<id>/
colab_sim.sh down    ── colab stop ─────────▶ 釋放（免費額度按時間算）
```

## 為什麼選這個方案

| 方案 | 結論 |
| --- | --- |
| **官方 Colab CLI**（2026-06 發布，現行 0.8.x） | ✅ 採用。官方維護，能開 GPU、執行本機 .py、上傳下載、背景/SSH，授權是一次性的貼碼流程，token 存在系統 keychain。 |
| 舊的社區 `colab-cli`、`colab-ssh`（ngrok/cloudflared 隧道） | ❌ 已停更或違反 Colab 使用條款的風險較高。 |
| 「本機執行階段」（Colab 介面連到自己電腦） | ❌ 反方向：用的是自己電腦的算力，不是 Colab GPU。 |
| 在 Chrome 裡操控 notebook（之前的做法） | ❌ 依賴頁面結構，JS 呼叫約 45 秒逾時，長任務要另外輪詢。 |

限制：CLI 只支援 **macOS / Linux**（不支援 Windows），需要 Python ≥ 3.12（用 `uv` 安裝時會自動處理）。

## 一次性設定（作者在自己的 Mac 上做，約 3 分鐘）

1. 安裝 `uv` 和 Colab CLI：
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh      # 已經有 uv 就跳過
   uv tool install google-colab-cli
   colab version                                         # 應該印出 0.8.1 或更新
   ```
2. 授權（只做一次）：
   ```bash
   cd <CEO 倉庫>
   research/bionics/colab/colab_sim.sh setup
   ```
   終端機會印出一個 `https://accounts.google.com/...` 網址。用**平常開 Colab 的那個 Google 帳號**打開、同意權限，
   頁面會顯示一段授權碼，複製後貼回終端機按 Enter。完成後 refresh token 存在 macOS 鑰匙圈（Keychain），
   **不會寫進倉庫**，之後的指令不再需要瀏覽器。
   - 要換帳號：`colab logout` 後再跑一次 `setup`。
   - 已經用 `gcloud` 的話，也可以改走 ADC：
     `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`，
     之後設 `export COLAB_AUTH=adc`，`colab_sim.sh` 就會自動加上 `--auth=adc`。
3. 一鍵驗證整條流程：
   ```bash
   research/bionics/colab/colab_sim.sh smoke
   research/bionics/colab/colab_sim.sh down
   ```
   會開一台 T4、同步程式碼、跑 `smoke.py`（環境資訊 + 10/100/1,000 條肌肉吞吐 + 10 代 ES 學習與剪斷恢復），
   結果在 `research/bionics/colab/runs/<id>/smoke_result.json`。`env.device_kind` 應該是 `Tesla T4`。

### 2026-12-10 首次實測（免費 T4）

`smoke` 全程 29.3 s，`device_kind = Tesla T4`，JAX 0.11.1。

| 肌肉 × batch | muscle-steps/s | 即時倍率（總 / 每個身體） |
| --- | --- | --- |
| 10 × 16 | 4.3e6 | 42.6× / 2.66× |
| 100 × 16 | 3.8e7 | 38.2× / 2.39× |
| 1000 × 1 | 2.4e7 | 2.36× |
| 1000 × 16 | 2.5e8 | 24.6× / 1.54× |

ES 學習（100 條肌肉、93 個共享參數）：56.0 → 39.8 mm，剪斷 23 條後 44.4 mm，恢復到 31.7 mm。

## 日常用法

```bash
S=research/bionics/colab/colab_sim.sh

$S up                                     # 開 T4（COLAB_GPU=L4 / A100 / H100 需要 Pro；COLAB_GPU=cpu 不要 GPU）
$S sync                                   # 每次改完 sim/ 的程式碼都要 sync

# 前台：輸出即時串流，結束碼會回傳（適合 < 30 分鐘、電腦不會睡眠的任務）
$S run sim/tangle_sim2.py bench --sizes 10,100,1000,10000
$S run sim/tangle_sim2.py transfer --n 100 --sizes 100,1000

# 背景：馬上返回 run id，筆電可以闔上
$S start sim/llm_cerebellum.py all --model Qwen/Qwen2.5-1.5B-Instruct
$S tail                                   # 最新一個 run 的最後 30 行與狀態（running / exit=0）
$S tail 20261210-123214-399c 100
$S ps                                     # 列出 VM 上所有 run
$S fetch                                  # 把 run 目錄（run.log + 所有輸出檔）拉回本機 runs/<id>/

$S status                                 # 看執行階段
$S down                                   # 用完一定要釋放
```

- `SCRIPT` 路徑相對於 `research/bionics/`；腳本在 `runs/<id>/` 目錄裡執行，所以 `cereb.npz`、`*_result.json` 這類輸出都會留在該 run 底下，`fetch` 一次拉回。
- `PYTHONPATH` 已包含 `sim/` 和 `colab/`，所以 `llm_cerebellum.py` 可以直接 `from tangle_sim2 import ...`。
- 參數經由環境變數逐一傳給腳本，不經過任何 shell，含空白或引號的參數也安全。
- HuggingFace 模型（Qwen 等）在 Colab 端下載，本機和雲端 Claude 容器都不必連 huggingface.co。
- 想直接進 VM 看看：`colab ssh -s bionics`（需要本機有 `~/.ssh/id_ed25519.pub`）；或 `colab url -s bionics --open` 在瀏覽器裡接上同一台 VM。

## 環境變數

| 變數 | 預設 | 說明 |
| --- | --- | --- |
| `COLAB_SESSION` | `bionics` | 執行階段名稱，可以同時開多台（例如 `COLAB_SESSION=a100 COLAB_GPU=A100`） |
| `COLAB_GPU` | `T4` | `T4` / `L4` / `G4` / `A100` / `H100` / `cpu` |
| `COLAB_IDLE_TIMEOUT` | `0` | 前台 `run` 多少秒沒有輸出就判定卡住；`0` = 不限（JAX 編譯常常沉默好幾十秒） |
| `COLAB_AUTH` | （空） | 空 = 預設 oauth2；`adc` = 用 gcloud 的 Application Default Credentials |
| `COLAB_BIN` | `colab` | 測試時換成假的 CLI |
| `BIONICS_REMOTE_DIR` | `/content/bionics` | VM 上的工作目錄 |

## 注意事項與取捨

- **費用 / 額度**：免費帳號有 T4，但每日 GPU 時數有上限且不保證；Pro 按 compute units 計費。`colab usage` 看餘額與目前耗用速率。執行階段閒置會被回收，**用完 `down`**。
- **背景任務的壽命**：VM 的存活由 kernel 活動維持。背景 run 在 VM 被回收時會一起消失，所以長任務請定期 `tail`（同時也是保活），並讓腳本自己定期存檔（例如每 N 代寫一次 npz）。重要結果跑完立刻 `fetch`。
- **VM 是一次性的**：`/content` 在 `down` 後全部清空。需要長期保存可以 `colab drivemount -s bionics` 掛載 Google Drive（會跳一次瀏覽器同意）。
- **祕密**：倉庫裡沒有任何 token。OAuth token 在 Keychain，session 中繼資料在 `~/.config/colab-cli/`，都不在倉庫內。`runs/` 和 `.last_run` 已被 `.gitignore`。
- **給 Claude 用**：Claude 的雲端容器目前被網路政策擋住 `colab.research.google.com`，所以由 作者的 Mac 執行 CLI。之後若要讓 Claude 代跑，可以在討論串裡請它開 Remote Control，在這台 Mac 上直接呼叫 `colab_sim.sh`（授權步驟仍需 作者本人做一次）。官方也附了給 agent 用的說明：[`skills/colab-operator/SKILL.md`](https://github.com/googlecolab/google-colab-cli/blob/main/skills/colab-operator/SKILL.md)。

## 檔案

| 檔案 | 用途 |
| --- | --- |
| `colab_sim.sh` | 本機入口（相容 macOS 內建 bash 3.2） |
| `remote_runner.py` | 透過 `colab exec -f` 送到 VM 上執行：解壓、前台/背景跑、tail、ps、打包 |
| `smoke.py` | 最小模擬：環境 + 吞吐 + 短 ES 學習，用來驗證流程 |
| `requirements-colab.txt` | Colab 映像沒有、但模擬需要的套件（目前不需要） |
| `tests/selftest.sh` | 離線自我測試：用 `tests/fake_colab.py` 代替真的 CLI 跑完整流程 |

自我測試（不需要 Google 帳號，只需要一個裝了 jax 的 Python）：

```bash
PYTHON=/path/to/python-with-jax research/bionics/colab/tests/selftest.sh   # 最後印出 SELFTEST OK
```
