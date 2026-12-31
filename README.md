# Persona Studio — Krea 2 人物建角與自動化 LoRA 訓練管線

端到端自動化 **Krea 2 真實人物 LoRA** 工作流：整合網頁建角工坊（**Persona Studio**）、模組化 Python 訓練與驗收引擎（**`pipeline/`**）、極簡 Google Colab 執行器（**`notebooks/Krea2_Runner.ipynb`**），以及 ComfyUI 8 步極速出圖工作流。

- **線上前端（Persona Studio）**：https://krea2-persona-studio.cloud.run
- **一鍵開啟 Colab 快速生圖測試（Turbo / LoRA）**：https://colab.research.google.com/github/ModernChen/krea2-persona-studio/blob/main/notebooks/Krea2_Colab_Inference.ipynb
- **一鍵開啟 Colab 自動訓練執行器**：https://colab.research.google.com/github/ModernChen/krea2-persona-studio/blob/main/notebooks/Krea2_Runner.ipynb

---

## 專案架構（已模組化）

```text
krea2-persona-studio/
├── server.js                      # 精簡 Express 啟動入口（支援 Cloud Run --no-build 部署）
├── src/
│   ├── services/
│   │   ├── gemini.js              # 共用 Gemini 生圖／2K 高清修復／標準正臉底圖轉換服務
│   │   └── packBuilder.js         # 封裝訓練包 ZIP（照片 + config.json + pipeline/ + Runner + ComfyUI）
│   └── routes/
│       ├── imageRoutes.js         # /api/generate-image, /api/enhance-image, /api/frontalize-anchor
│       └── packRoutes.js          # /api/export-pack
├── public/                        # Persona Studio 前端介面（IndexedDB 自動存檔 + .persona.json 備份）
├── pipeline/                      # 獨立 Python 訓練、驗收與推論引擎（可跨 Colab / 本機 / 雲端 GPU 執行）
│   ├── config.py                  # PipelineConfig 與 config.json 載入／GPU 顯存偵測
│   ├── deps.py                    # 自動安裝 ostris/ai-toolkit、Diffusers、spandrel、InsightFace
│   ├── autogen.py                 # Stage 0（選用）：Nano Banana 3 鎖臉自動建角
│   ├── preprocess.py              # Stage 1：EXIF 校正 ＋ 免費 Real-ESRGAN (spandrel) 低畫質放大
│   ├── caption.py                 # Stage 2：Qwen3-VL-4B-Instruct 鎖臉打標
│   ├── train_krea2.py             # Stage 3：ostris/ai-toolkit Krea-2-Raw LoRA 訓練與權重檢查
│   ├── evaluate.py                # Stage 4：Krea-2-Turbo 8 步驗收 ＋ InsightFace 自動相似度挑冠軍
│   ├── infer.py                   # 獨立推論引擎：Krea-2-Turbo / Raw 互動生圖 ＋ LoRA 熱插拔
│   ├── ui_gradio.py               # Gradio 暗黑工作室網頁 ＋ 內建標準 MCP Server
│   ├── agent_worker.py            # Colab 背景 AI 代操監聽器（Google Drive 指令佇列 ＋ 遠端關機）
│   ├── agent_client.py            # AI 端命令列客戶端（Drive 佇列雙軌模式）
│   ├── drive_storage.py           # 雙後端 Google Drive 儲存層（Antigravity gdrive CLI ／ Linux VPS rclone）
│   ├── colab_cli_client.py        # 免開瀏覽器 Colab GPU 全自動控制器（google-colab-cli ＋ 閒置自動關機）
│   └── cli.py                     # 統一命令列入口（支援 run / setup / infer / ui）
├── docs/
│   └── VPS_AGENT_COLAB_GUIDE.md   # 給 Linux VPS ＋ Discord 雲端 Agent 閱讀的完整操作規格書
├── notebooks/
│   ├── Krea2_Runner.ipynb         # 極簡 4-Cell Colab 訓練執行器（自動拉取最新 pipeline/）
│   └── Krea2_Colab_Inference.ipynb # 一鍵啟動雙軌工作站（手動 Gradio 網頁 ＋ AI 遠端代操）
└── workflows/
    └── ComfyUI_Krea2_Turbo_LoRA_Workflow.json
```

---

## 快速開始

### 1. 準備人物訓練素材（Persona Studio）
1. 打開 https://krea2-persona-studio.cloud.run 並填入你的 Gemini API Key（僅暫存於瀏覽器分頁，絕不寫入伺服器或本機硬碟）。
2. 上傳 1 張原圖：
   - 若不是正面照或背景雜亂，點 **「🎯 轉正臉底圖」** 轉為標準 1:1 2K 正臉基準圖；
   - 若解析度較低，點 **「🔍 2K 修復」** 進行前後對比保真還原。
3. 點擊 **「🚀 一鍵批次生成全部鏡頭」**（支援本機 IndexedDB 自動存檔與斷點續生）。
4. 挑選核准照片後點右上角 **「📦 匯出訓練包 (ZIP)」**。

### 2. Google Colab 自動訓練與自動挑冠軍
1. 將 ZIP 內的 `input_photos/` 上傳到 Google Drive：`MyDrive/Krea2_AutoPipeline/input_photos/`。
2. 在 Google Colab 開啟 ZIP 裡的 `*_Colab_Runner.ipynb`（或直接從本 Repo 開啟 `notebooks/Krea2_Runner.ipynb`）。
3. 於 Colab 左側「密鑰 (Secrets)」填入 `HF_TOKEN`（需先於 Hugging Face 同意 `krea/Krea-2-Raw` 與 `krea/Krea-2-Turbo` 條款）。
4. 切換至 A100 或 L4 GPU → **執行階段 → 全部執行**。
   - 若想只重跑特定階段，在表單的 `RUN_STAGES` 改為 `preprocess`、`caption`、`train` 或 `eval` 即可。

### 3. ComfyUI 8 步極速出圖
1. 從 Google Drive 的 `outputs/<PROJECT_NAME>/BEST_LORA/` 下載冠軍檔 `<PROJECT_NAME>_BEST.safetensors`，放入 ComfyUI 的 `models/loras/`。
2. 將 ZIP 內的 `*_ComfyUI_Krea2_Turbo.json` 拖進 ComfyUI 畫布即可直接出圖。

---

## 本機開發

```bash
npm install
npm start
# 開啟 http://localhost:8080
```

### 命令列測試 Python 訓練引擎

```bash
python3 -m pipeline.cli show-config
python3 -m pipeline.cli run --config config.json --stages preprocess,caption
```

### 免開瀏覽器全自動控制 Colab GPU（`google-colab-cli` 模式）

透過官方 [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) ＋ `gdrive` CLI，無須手動開啟 Colab 網頁或點擊 `drive.mount()`，即可從終端機或 Antigravity 雲端對話自動開機、生圖／練 LoRA、將成品存回 `Krea2_AutoPipeline/` 並釋放 GPU：

```bash
# 查看登入狀態、Compute Units 餘額、活躍節點與 Drive 上可用 LoRA
python3 -m pipeline.colab_cli_client status

# 自動開 L4（或重用已載入模型的暖節點）生成圖片並存回 Drive
python3 -m pipeline.colab_cli_client generate \
  --prompt "editorial portrait of a Taiwanese woman at golden hour" \
  --gpu L4 --model turbo --resolution 896x1152 --num-images 2

# 遠端訓練 LoRA（預設跑完自動關機釋放 GPU）
python3 -m pipeline.colab_cli_client train \
  --project anna_v1 --trigger annk2 --subject woman --gpu A100

# 立即關閉 Colab GPU 停止扣點
python3 -m pipeline.colab_cli_client stop -s krea2
```

