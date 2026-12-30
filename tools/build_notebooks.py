#!/usr/bin/env python3
"""Single-source Colab Notebook compiler for Krea 2 Modular ComfyUI.

Run from repository root:
    python3 tools/build_notebooks.py

Generates:
    notebooks/Krea2_Modular_ComfyUI.ipynb

Every generated code cell is syntax-checked via Python's built-in compile()
so broken notebooks are caught before committing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
SLASH_FIX_PATH = ROOT / "tools" / "userdata_slash_fix.py"
OUTPUT_NOTEBOOK = ROOT / "notebooks" / "Krea2_Modular_ComfyUI.ipynb"


def _md(text: str) -> Dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def _code(source: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "metadata": {"cellView": "form"},
        "execution_count": None,
        "outputs": [],
        "source": source,
    }


def build_krea2_modular_cells(slash_fix_src: str) -> List[Dict[str, Any]]:
    """Build the ordered Markdown + Code cells for Krea2_Modular_ComfyUI.ipynb."""
    return [
        _md(
            """# Krea 2 模組化 ComfyUI 工作站｜Google Colab（L4 / A100）

將 **ComfyUI** 當作背景無頭引擎，透過 `comfy_modular` 積木編譯器動態組裝 **Krea 2（Turbo / Raw）＋ 多顆人物 LoRA** 工作流，並同時支援匯出整齊排版的 **ComfyUI 畫布 UI JSON**。

| 步驟 | 功能 | 說明 |
|---|---|---|
| ① 環境檢查＋安裝 | 檢查 L4/A100 與硬碟 → 安裝 ComfyUI ＋ 選配 Krea 2 社群黃金節點 | 不符合硬體直接停止，避免白下載 |
| ② 下載模型與 LoRA | 下載 Krea 2 FP8 / Qwen3-VL / VAE，並自動同步 Drive 訓練好的冠軍 LoRA | 可選 Drive 快取與 Krea 2 Raw |
| ③ 啟動無頭引擎 | 背景啟動 ComfyUI（`127.0.0.1:8188`）、直寫 Drive 輸出並自動匯入 UI 工作流 | 隔離 `secrets.json` 與作品資料夾 |
| ③-b（選用）開畫布 | 用 Colab 內建代理或 Cloudflare 通道打開 ComfyUI 畫布微調節點 | 內建 `%2F` 代理 404 修補 |
| ④ 模組化一鍵生圖 | 免開畫布直接用表單生圖，即時顯示 WebSocket 步數與預估剩餘時間 | 跑完自動驗證接線與存檔 |
| ⑤ 診斷除錯 | 檢視 GPU 顯存、記憶體與 ComfyUI 錯誤日誌 | 出錯時跑這格 |

> **建議設定**：在 Colab 左側欄「🔑 密鑰 (Secrets)」新增唯讀 `HF_TOKEN` 並開啟筆記本存取權，可大幅加速 Hugging Face 下載並避免匿名限速。
"""
        ),
        _code(
            "#@title ① 環境檢查 ＋ 安裝 ComfyUI ＋ 選裝 Krea 2 社群黃金節點包\n"
            "#@markdown ### 套件來源\n"
            "REPO_BRANCH = 'main'  #@param {type:'string'}\n"
            "#@markdown ### Krea 2 社群熱門節點（可自由勾選，不需要可取消以加快安裝）\n"
            "#@markdown - **NAG**：讓 8 步 Turbo（CFG=1）也能使用負向提示詞避雷\n"
            "INSTALL_KREA2_NAG = True  #@param {type:'boolean'}\n"
            "#@markdown - **ControlNet**：Krea 2 Control-LoRA（Pose / Depth / Canny）\n"
            "INSTALL_KREA2_CONTROLNET = True  #@param {type:'boolean'}\n"
            "#@markdown - **StyleTransfer**：免訓練單圖／雙圖風格遷移\n"
            "INSTALL_KREA2_STYLE = True  #@param {type:'boolean'}\n"
            "#@markdown - **Identity Edit**：鎖臉指令改圖（comfyui-krea2edit ＋ ostris-edit）\n"
            "INSTALL_KREA2_EDIT = True  #@param {type:'boolean'}\n"
            "#@markdown - **進階分區與平衡（選配）**：Rebalance-Pack ＋ Krea2-Regional（多角色分區 LoRA / Detailer）\n"
            "INSTALL_REBALANCE_REGIONAL = False  #@param {type:'boolean'}\n"
            f"SLASH_FIX_SRC = {slash_fix_src!r}\n"
            """import os, shutil, subprocess, sys, torch
from pathlib import Path

if not torch.cuda.is_available():
    raise RuntimeError('未偵測到 GPU：請到「執行階段 → 變更執行階段類型」選 L4 或 A100 GPU 後重跑。')

gpu_name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
drv = subprocess.run(
    ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
    capture_output=True, text=True
).stdout.strip()
free_gb = shutil.disk_usage('/content').free / (1024 ** 3)
print(f'GPU: {gpu_name} | capability {cap} | VRAM {vram_gb:.1f} GiB | driver {drv} | free disk {free_gb:.1f} GiB')

if cap < (8, 0):
    raise RuntimeError(f'目前顯卡算力 {cap} 低於 8.0（FP8/BF16 需要 L4 / A100），已中止安裝。')
if free_gb < 30.0:
    raise RuntimeError(f'磁碟僅剩 {free_gb:.1f} GiB，不足以放置 ComfyUI 與 Krea 2 模型，請重新配置執行階段。')
print('✅ 硬體前置檢查通過，開始安裝...')

try:
    from google.colab import userdata
    token = (userdata.get('HF_TOKEN') or '').strip()
    if token:
        os.environ['HF_TOKEN'] = token
        print('🔑 已讀取 Colab Secrets 中的 HF_TOKEN')
except Exception:
    print('ℹ️ 未設定 HF_TOKEN，將使用匿名下載（建議於左側密鑰設定唯讀權杖）')

def git_sync(url: str, dest: Path, branch: str = '') -> None:
    if not dest.exists():
        cmd = ['git', 'clone', '--depth', '1']
        if branch:
            cmd += ['--branch', branch]
        cmd += [url, str(dest)]
        subprocess.run(cmd, check=True)
    else:
        subprocess.run(['git', '-C', str(dest), 'pull', '--ff-only'], check=False)

COMFY = Path('/content/ComfyUI')
STUDIO = Path('/content/krea2-persona-studio')

git_sync('https://github.com/Comfy-Org/ComfyUI.git', COMFY)
git_sync('https://github.com/ModernChen/krea2-persona-studio.git', STUDIO, branch=REPO_BRANCH)

subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q', '-r', str(COMFY / 'requirements.txt'), 'huggingface_hub', 'hf_transfer'],
    check=True,
)
if (COMFY / 'manager_requirements.txt').exists():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(COMFY / 'manager_requirements.txt')], check=True)

# 安裝 Colab 代理 %2F 路徑修補節點
fix_dir = COMFY / 'custom_nodes' / 'colab_userdata_slash_fix'
fix_dir.mkdir(parents=True, exist_ok=True)
(fix_dir / '__init__.py').write_text(SLASH_FIX_SRC, encoding='utf-8')

# 依勾選安裝 Krea 2 社群節點包
custom_packs = []
if INSTALL_KREA2_NAG:
    custom_packs.append(('ComfyUI-Krea2-NAG', 'https://github.com/iljung1106/ComfyUI-Krea2-NAG.git'))
if INSTALL_KREA2_CONTROLNET:
    custom_packs.append(('comfyui-krea2-controlnet', 'https://github.com/facok/comfyui-krea2-controlnet.git'))
if INSTALL_KREA2_STYLE:
    custom_packs.append(('ComfyUI-Krea2-StyleTransfer', 'https://github.com/nkxx188/ComfyUI-Krea2-StyleTransfer.git'))
if INSTALL_KREA2_EDIT:
    custom_packs.append(('comfyui-krea2edit', 'https://github.com/lbouaraba/comfyui-krea2edit.git'))
    custom_packs.append(('ComfyUI-Krea2-Ostris-Edit', 'https://github.com/ostris/ComfyUI-Krea2-Ostris-Edit.git'))
if INSTALL_REBALANCE_REGIONAL:
    custom_packs.append(('Rebalance-Pack', 'https://github.com/nova452/Rebalance-Pack.git'))
    custom_packs.append(('ComfyUI-Krea2-Regional', 'https://github.com/januspluto/ComfyUI-Krea2-Regional.git'))

for pack_name, pack_url in custom_packs:
    target_dir = COMFY / 'custom_nodes' / pack_name
    print(f'📦 安裝節點包：{pack_name}')
    git_sync(pack_url, target_dir)
    req_file = target_dir / 'requirements.txt'
    if req_file.is_file():
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(req_file)], check=False)

if str(STUDIO) not in sys.path:
    sys.path.insert(0, str(STUDIO))
print('✅ 安裝完成！已安裝自訂節點包：', [name for name, _ in custom_packs] or ['(僅官方原生節點)'])
"""
        ),
        _code(
            """#@title ② 下載 Krea 2 模型 ＋ 自動同步 Google Drive 冠軍人物 LoRA
USE_DRIVE_CACHE = False  #@param {type:"boolean"}
INCLUDE_KREA2_RAW = False  #@param {type:"boolean"}
SYNC_PERSONA_LORAS = True  #@param {type:"boolean"}
PERSONA_DRIVE_ROOT = "/content/drive/MyDrive/Krea2_AutoPipeline/outputs"  #@param {type:"string"}

import os, shutil, time
from pathlib import Path
from huggingface_hub import hf_hub_download

os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
COMFY = Path('/content/ComfyUI')
CACHE = None

if USE_DRIVE_CACHE or SYNC_PERSONA_LORAS:
    from google.colab import drive
    if not Path('/content/drive/MyDrive').exists():
        drive.mount('/content/drive')

if USE_DRIVE_CACHE:
    CACHE = Path('/content/drive/MyDrive/Krea2_Models_Cache')
    CACHE.mkdir(parents=True, exist_ok=True)

MODEL_FILES = [
    ('Comfy-Org/Krea-2', 'split_files/diffusion_models/krea2_turbo_fp8_scaled.safetensors', 'diffusion_models'),
    ('Comfy-Org/Krea-2', 'split_files/text_encoders/qwen3vl_4b_fp8_scaled.safetensors', 'text_encoders'),
    ('Comfy-Org/Krea-2', 'split_files/vae/qwen_image_vae.safetensors', 'vae'),
]
if INCLUDE_KREA2_RAW:
    MODEL_FILES.append(
        ('Comfy-Org/Krea-2', 'split_files/diffusion_models/krea2_raw_fp8_scaled.safetensors', 'diffusion_models')
    )

t0 = time.time()
for repo_id, hf_path, subfolder in MODEL_FILES:
    fname = Path(hf_path).name
    target = COMFY / 'models' / subfolder / fname
    target.parent.mkdir(parents=True, exist_ok=True)
    cached = (CACHE / fname) if CACHE else None

    if not target.is_file():
        if cached and cached.is_file():
            print(f'📁 從 Drive 快取複製：{fname}')
            shutil.copy2(str(cached), str(target))
        else:
            print(f'⬇️ 下載 {repo_id}/{hf_path} ...')
            downloaded = Path(hf_hub_download(repo_id=repo_id, filename=hf_path, local_dir='/content/hf_cache'))
            shutil.move(str(downloaded), str(target))
    if cached and not cached.is_file():
        print(f'💾 備份到 Drive 快取：{fname}')
        shutil.copy2(str(target), str(cached))
    print(f'  ✓ {subfolder}/{fname} ({target.stat().st_size / (1024**3):.2f} GiB)')

synced_loras = []
if SYNC_PERSONA_LORAS:
    lora_dest = COMFY / 'models' / 'loras'
    lora_dest.mkdir(parents=True, exist_ok=True)
    root = Path(PERSONA_DRIVE_ROOT)
    if root.is_dir():
        for src in sorted(root.glob('*/BEST_LORA/*.safetensors')):
            dst = lora_dest / src.name
            if not dst.exists():
                shutil.copy2(str(src), str(dst))
            synced_loras.append(src.name)
    print('🎭 已同步人物 LoRA：', synced_loras or ['(尚未找到 BEST_LORA/*.safetensors，可手動放進 models/loras/)'])

print(f'✅ 模型與 LoRA 準備完成（耗時 {(time.time() - t0) / 60:.1f} 分鐘）')
"""
        ),
        _code(
            """#@title ③ 啟動無頭 ComfyUI 引擎 ＋ 自動匯入模組化工作流（API + UI JSON）
SAVE_TO_DRIVE = True  #@param {type:"boolean"}
SAVE_API_KEYS = False  #@param {type:"boolean"}
DEFAULT_TRIGGER_WORD = "k2char"  #@param {type:"string"}

import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

COMFY = Path('/content/ComfyUI')
STUDIO = Path('/content/krea2-persona-studio')
if str(STUDIO) not in sys.path:
    sys.path.insert(0, str(STUDIO))

DATA = Path('/content/krea2_modular_data')
if SAVE_TO_DRIVE:
    from google.colab import drive
    if not Path('/content/drive/MyDrive').exists():
        drive.mount('/content/drive')
    DATA = Path('/content/drive/MyDrive/Krea2_Modular')

DATA.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT = DATA / 'output'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
SECRETS_PATH = (DATA / 'secrets.json') if SAVE_API_KEYS else Path('/content/krea2_secrets.json')

# 關閉舊行程避免重複佔用 8188
if 'comfy_proc' in globals() and comfy_proc.poll() is None:
    comfy_proc.terminate()
    comfy_proc.wait()
    print('🔄 已關閉舊的 ComfyUI 行程')

# 設定 ComfyUI Manager 安全層級
mgr_cfg = COMFY / 'user' / '__manager' / 'config.ini'
mgr_cfg.parent.mkdir(parents=True, exist_ok=True)
if not mgr_cfg.exists():
    mgr_cfg.write_text('[default]\\nsecurity_level = normal-\\n', encoding='utf-8')

# 透過 comfy_modular 自動編譯一份整齊排版的 Krea 2 UI 工作流放進側邊欄
from comfy_modular import create_default_compiler

lora_files = sorted(p.name for p in (COMFY / 'models' / 'loras').glob('*.safetensors'))
starter_loras = [{'name': lora_files[0], 'strength': 0.95, 'group': 'character', 'enabled': True}] if lora_files else []
starter_spec = {
    'adapter': 'krea2_turbo',
    'task': 't2i',
    'prompt': f'{DEFAULT_TRIGGER_WORD}, candid 35mm portrait in golden hour light, natural skin texture, shallow depth of field',
    'size': {'aspect': '3:4', 'long_side': 1344},
    'sampler': {'seed': 42, 'steps': 8, 'cfg': 1.0},
    'modules': {'loras': starter_loras},
    'output': {'filename_prefix': 'Krea2_Modular', 'export_ui_json': True},
}
compiled_starter = create_default_compiler().compile(starter_spec)
wf_dir = COMFY / 'user' / 'default' / 'workflows'
wf_dir.mkdir(parents=True, exist_ok=True)
ui_wf_path = wf_dir / 'Krea2_Modular_Turbo.json'
ui_wf_path.write_text(json.dumps(compiled_starter.ui_workflow, ensure_ascii=False, indent=2) + '\\n', encoding='utf-8')
print(f'🧩 已匯出模組化畫布工作流：{ui_wf_path}（{len(compiled_starter.ui_workflow["nodes"])} 節點）')

# 啟動 ComfyUI：直接用 --output-directory 指向 Drive（不用 symlink 避開安全檢查）
comfy_log = open('/content/comfyui.log', 'w', encoding='utf-8')
comfy_proc = subprocess.Popen(
    [
        sys.executable, 'main.py',
        '--listen', '127.0.0.1',
        '--port', '8188',
        '--output-directory', str(OUTPUT_ROOT),
        '--enable-cors-header',
        '--enable-compress-response-body',
        '--enable-manager',
    ],
    cwd=str(COMFY),
    stdout=comfy_log,
    stderr=subprocess.STDOUT,
)

for _ in range(180):
    try:
        urllib.request.urlopen('http://127.0.0.1:8188/system_stats', timeout=2)
        break
    except Exception:
        time.sleep(2)
else:
    print(Path('/content/comfyui.log').read_text(encoding='utf-8', errors='ignore')[-3000:])
    raise RuntimeError('ComfyUI 啟動超時，請檢查上方錯誤紀錄。')

print(f'🚀 ComfyUI 已就緒（127.0.0.1:8188）')
print(f'📁 輸出目錄：{OUTPUT_ROOT}')
print(f'🔐 金鑰存放：{SECRETS_PATH}')
"""
        ),
        _code(
            """#@title ③-b（選用）打開 ComfyUI 畫布介面（Colab 內建代理 或 Cloudflare 備援）
USE_CLOUDFLARE_TUNNEL = False  #@param {type:"boolean"}

import re, subprocess, time
from pathlib import Path

if not USE_CLOUDFLARE_TUNNEL:
    from google.colab import output
    print('👉 點擊下方連結開啟 ComfyUI 畫布（需與 Colab 登入同一個 Google 帳號）：')
    output.serve_kernel_port_as_window(8188, anchor_text='🎨 開啟 Krea 2 ComfyUI 畫布')
else:
    # Cloudflare 通道輸出寫入檔案，絕不接 PIPE（避免緩衝區塞滿卡死）
    cf = Path('/content/cloudflared')
    if not cf.exists():
        subprocess.run(
            ['wget', '-q', '-O', str(cf), 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'],
            check=True,
        )
        cf.chmod(0o755)
    if 'cf_proc' in globals() and cf_proc.poll() is None:
        cf_proc.terminate()
        cf_proc.wait()
    log_path = Path('/content/cloudflared.log')
    log_path.write_text('', encoding='utf-8')
    cf_proc = subprocess.Popen(
        [str(cf), 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:8188'],
        stdout=open(log_path, 'a', encoding='utf-8'),
        stderr=subprocess.STDOUT,
    )
    public_url = None
    for _ in range(60):
        time.sleep(1)
        m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', log_path.read_text(encoding='utf-8', errors='ignore'))
        if m:
            public_url = m.group(0)
            break
    print('⚠️ 此網址無密碼保護，切勿外流：', public_url or '（未取得網址，請看 /content/cloudflared.log）')
"""
        ),
        _code(
            """#@title ④ 透過 comfy_modular 無頭引擎一鍵生圖（即時步數 + 剩餘時間 + Phase 3 積木開關）
ADAPTER = "krea2_turbo"  #@param ["krea2_turbo", "krea2_raw"]
PROMPT = "k2char, single woman in beige trench coat at an outdoor Parisian coffee shop during golden hour, candid 35mm portrait, natural skin texture, shallow depth of field"  #@param {type:"string"}
NEGATIVE_PROMPT = ""  #@param {type:"string"}
LORA_NAME = ""  #@param {type:"string"}
LORA_STRENGTH = 0.95  #@param {type:"number"}
ASPECT = "3:4"  #@param ["1:1", "3:4", "4:3", "2:3", "3:2", "16:9", "9:16"]
LONG_SIDE = 1344  #@param {type:"integer"}
STEPS = 8  #@param {type:"integer"}
SEED = -1  #@param {type:"integer"}
#@markdown ### Phase 3 可插拔積木開關（關閉時完全不進圖）
ENABLE_NAG = False  #@param {type:"boolean"}
ENABLE_UPSCALE = False  #@param {type:"boolean"}
ENABLE_TWO_PASS_REFINE = False  #@param {type:"boolean"}
EXPORT_UI_JSON = True  #@param {type:"boolean"}

import json, sys
from pathlib import Path
from IPython.display import Image as _IPyImage, display

STUDIO = Path('/content/krea2-persona-studio')
if str(STUDIO) not in sys.path:
    sys.path.insert(0, str(STUDIO))

from comfy_modular import ComfyClient, create_default_compiler

COMFY = Path('/content/ComfyUI')
chosen_lora = LORA_NAME.strip()
if not chosen_lora:
    found = sorted(p.name for p in (COMFY / 'models' / 'loras').glob('*.safetensors'))
    if found:
        chosen_lora = found[0]
        print(f'🎭 自動選用 LoRA：{chosen_lora}')

loras = [{'name': chosen_lora, 'strength': float(LORA_STRENGTH), 'group': 'character', 'enabled': True}] if chosen_lora else []

spec = {
    'adapter': ADAPTER,
    'task': 't2i',
    'prompt': PROMPT,
    'negative_prompt': NEGATIVE_PROMPT,
    'size': {'aspect': ASPECT, 'long_side': int(LONG_SIDE)},
    'sampler': {'steps': int(STEPS), 'seed': int(SEED)},
    'modules': {
        'loras': loras,
        'krea2_nag': {'enabled': bool(ENABLE_NAG), 'negative_prompt': NEGATIVE_PROMPT},
        'upscale': {'enabled': bool(ENABLE_UPSCALE), 'scale': 2.0, 'refine': bool(ENABLE_TWO_PASS_REFINE)},
    },
    'output': {'filename_prefix': 'Krea2_Modular/run', 'export_ui_json': bool(EXPORT_UI_JSON)},
}

compiler = create_default_compiler()
compiled = compiler.compile(spec)
print(f'🧩 編譯完成：{compiled.meta["node_count"]} 節點 | 尺寸 {compiled.meta["width"]}x{compiled.meta["height"]} | seed {compiled.meta["seed"]}')

if EXPORT_UI_JSON and compiled.ui_workflow is not None:
    saved_ui = DATA / 'last_workflow_ui.json'
    saved_ui.write_text(json.dumps(compiled.ui_workflow, ensure_ascii=False, indent=2) + '\\n', encoding='utf-8')
    print(f'📐 同步匯出畫布 UI JSON：{saved_ui}')

client = ComfyClient('http://127.0.0.1:8188', stats_path=DATA / 'stats.json', enable_ws=True)
try:
    def _progress(info):
        print(
            f"  [{info['stage']}] step {info['step']}/{info['max_steps']} "
            f"({info['progress_pct']}%) | 已跑 {info['elapsed_sec']}s | 預估剩餘 ~{info['eta_sec']}s",
            flush=True,
        )

    res = client.run_compiled(compiled, out_dir=DATA / 'downloads', on_progress=_progress)
    print(f'✅ 生成完成！耗時 {res.elapsed_sec}s | seed={res.meta["seed"]}')
    for p in res.downloaded_paths:
        print('🖼️ 檔案：', p)
        display(_IPyImage(filename=str(p), width=512))
finally:
    client.close()
"""
        ),
        _code(
            """#@title ⑤ 診斷除錯（檢視 GPU / 記憶體 / ComfyUI 錯誤日誌）
import subprocess
from pathlib import Path

print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
print(subprocess.run(['free', '-h'], capture_output=True, text=True).stdout)
log_file = Path('/content/comfyui.log')
if log_file.is_file():
    lines = log_file.read_text(encoding='utf-8', errors='ignore').splitlines()
    keys = ('error', 'Error', 'Traceback', 'out of memory', 'IMPORT FAILED', 'Prompt executed')
    filtered = [line for line in lines if any(k in line for k in keys)]
    print('---- ComfyUI 關鍵日誌 ----')
    print('\\n'.join(filtered[-60:]) or '(無錯誤紀錄)')
else:
    print('(尚未產生 /content/comfyui.log)')
"""
        ),
    ]


def build_all() -> Path:
    slash_fix_src = SLASH_FIX_PATH.read_text(encoding="utf-8")
    cells = build_krea2_modular_cells(slash_fix_src)

    # Syntax self-check every generated code cell before writing
    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            compile(cell["source"], f"{OUTPUT_NOTEBOOK.name}:cell_{idx}", "exec")

    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    OUTPUT_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[OK] Built {OUTPUT_NOTEBOOK.relative_to(ROOT)} ({len(cells)} cells, syntax verified)")
    return OUTPUT_NOTEBOOK


if __name__ == "__main__":
    build_all()
