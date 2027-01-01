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
OUTPUT_NOTEBOOK_KREA2 = ROOT / "notebooks" / "Krea2_Modular_ComfyUI.ipynb"
OUTPUT_NOTEBOOK_STUDIO = ROOT / "notebooks" / "Krea2_H3_Studio.ipynb"
OUTPUT_NOTEBOOK = OUTPUT_NOTEBOOK_KREA2  # backward-compat alias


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


def build_krea2_h3_studio_cells(slash_fix_src: str) -> List[Dict[str, Any]]:
    """Build cross-modal Krea 2 + MiniMax H3 (ComfyUI / Tela + Plato Keys) Colab studio notebook."""
    return [
        _md(
            """# Krea 2 × MiniMax H3 跨模態模組化工作室｜Google Colab（L4 / G4 / A100 / H100 全支援）

同一套 `comfy_modular` 引擎，支援 **Krea 2 人物定妝照 → MiniMax H3 會說話短片**，並內建 **雙影片後端（`H3_BACKEND="auto"`）**：

### GPU 自動分級與雙後端路由（零踩雷）
- **L4 (24GB, `sm_89`)**：`auto` 自動啟用 **Tela C++20/CUDA 裸機引擎**（比 ComfyUI 快 1.4×–1.8×）＋ **INT4 ＋ Plato Keys (4B)** 省硬碟提速
- **G4 (96GB, `sm_120` Blackwell)**：`auto` 自動啟用 **Tela ＋ 原生 NVFP4**（頂級加速）
- **A100 (40GB/80GB, `sm_80`) / H100 (`sm_90`)**：Tela 不支援 `sm_80`/`sm_90`，`auto` 自動安全回退 **ComfyUI (`toybox_selflift`)**，80GB 卡自動啟用 `--highvram`
- **防燒點數保護**：Cell ④ 內建 `AUTO_DISCONNECT_WHEN_DONE` 開關，高階卡跑完自動斷線釋放計費。

### 硬碟空間參考
- **Tela (L4) + INT4 + Plato Key 4B**：H3 僅約 **26 GB**（較 32B 編碼器大幅瘦身，並與 ComfyUI 共用同一個 `models/` 目錄零重複）
- **ComfyUI `prism_lite`**：約 **48 GB** ｜ Krea 2 ＋ ComfyUI `prism_lite`：約 **66 GB** ｜ 升級 `toybox_selflift`：**+13 GB**
"""
        ),
        _code(
            "#@title ① GPU 分級偵測 ＋ 雙後端路由（Tela/ComfyUI）＋ 動態磁碟預算檢查\n"
            "REPO_BRANCH = 'main'  #@param {type:'string'}\n"
            "#@markdown ### 影片推論後端（`auto`：L4/G4 自動走 Tela 加速；A100/H100 自動回退 ComfyUI）\n"
            "H3_BACKEND = 'auto'  #@param ['auto', 'tela', 'comfyui']\n"
            "TELA_VERSION = '0.6.3'  #@param {type:'string'}\n"
            "TELA_QUANT = 'auto'  #@param ['auto', 'int4', 'int8', 'nvfp4']\n"
            "#@markdown ### Tela Plato Keys（用 4B/8B BF16 小編碼器取代 32B，省硬碟且編碼快 4×）\n"
            "TELA_PLATO_KEY = '4b'  #@param ['off', '4b', '8b']\n"
            "#@markdown ### ComfyUI H3 加速方案（僅 ComfyUI 後端使用；`auto` 依顯存選）\n"
            "H3_PROFILE = 'auto'  #@param ['auto', 'prism_lite', 'toybox_selflift']\n"
            "#@markdown ### 選配模組（會即時納入下方硬碟空間檢查）\n"
            "INSTALL_KREA2 = True  #@param {type:'boolean'}\n"
            "INSTALL_H3_CONTROLNET = False  #@param {type:'boolean'}\n"
            "INSTALL_PH3_IMAGE = False  #@param {type:'boolean'}\n"
            "INCLUDE_LOCAL_REWRITER = False  #@param {type:'boolean'}\n"
            f"SLASH_FIX_SRC = {slash_fix_src!r}\n"
            """import os, shutil, subprocess, sys, torch
from pathlib import Path

if not torch.cuda.is_available():
    raise RuntimeError('未偵測到 GPU：請切換至 L4、G4、A100 或 H100 GPU 後重跑。')

gpu_name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
GPU_VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
drv = subprocess.run(
    ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
    capture_output=True, text=True
).stdout.strip()
free_gb = shutil.disk_usage('/content').free / (1024 ** 3)

if cap < (8, 0):
    raise RuntimeError(f'算力 {cap} 低於 8.0，跑不動 H3 int8/Tela 模型，請換 L4、G4、A100 或 H100。')
if int(drv.split('.')[0]) < 580:
    raise RuntimeError(f'驅動 {drv} 低於 580（H3 int8 ConvRot / Tela cu134 需要 CUDA 13），請換一台執行階段。')

# 先同步 repo 以使用單一真源 resolve_h3_backend / resolve_tela_quant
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
git_sync('https://github.com/ModernChen/krea2-persona-studio.git', STUDIO, branch=REPO_BRANCH)
if str(STUDIO) not in sys.path:
    sys.path.insert(0, str(STUDIO))

from comfy_modular import detect_gpu_tier, resolve_h3_backend, resolve_tela_quant

BACKEND_INFO = resolve_h3_backend(cap, H3_BACKEND)
RESOLVED_H3_BACKEND = BACKEND_INFO['backend']
RESOLVED_TELA_QUANT = resolve_tela_quant(cap, TELA_QUANT) if RESOLVED_H3_BACKEND == 'tela' else 'int8'
if RESOLVED_H3_BACKEND == 'tela' and INSTALL_H3_CONTROLNET and RESOLVED_TELA_QUANT != 'int8':
    print(f'ℹ️ 已勾選 INSTALL_H3_CONTROLNET：Tela H3 ControlNet 需 INT8 DiT，自動由 {RESOLVED_TELA_QUANT} 切換為 int8。')
    RESOLVED_TELA_QUANT = 'int8'
RESOLVED_PLATO_KEY = TELA_PLATO_KEY if RESOLVED_H3_BACKEND == 'tela' else 'off'

if H3_PROFILE == 'auto':
    RESOLVED_H3_PROFILE = 'toybox_selflift' if GPU_VRAM_GB >= 36.0 else 'prism_lite'
else:
    RESOLVED_H3_PROFILE = H3_PROFILE

# 動態計算實際磁碟需求 + 16 GiB 安全緩衝
if RESOLVED_H3_BACKEND == 'tela':
    dit_gb = 21 if RESOLVED_TELA_QUANT == 'int8' else 13
    enc_gb = 9 if RESOLVED_PLATO_KEY == '4b' else (18 if RESOLVED_PLATO_KEY == '8b' else 16)
    required_gb = (12 if (INSTALL_KREA2 or INSTALL_PH3_IMAGE) else 2) + dit_gb + enc_gb + 5
else:
    required_gb = 12 + 37  # ComfyUI + H3 PRISM base
    if RESOLVED_H3_PROFILE == 'toybox_selflift':
        required_gb += 13

if INSTALL_KREA2:
    required_gb += 18
if INSTALL_H3_CONTROLNET:
    required_gb += 7
if INSTALL_PH3_IMAGE:
    required_gb += 10
if INCLUDE_LOCAL_REWRITER:
    required_gb += 7
safe_required_gb = required_gb + 16

print(f'GPU: {gpu_name} | capability {cap} | VRAM {GPU_VRAM_GB:.1f} GiB | driver {drv}')
print(f"🧭 H3 影片後端：{RESOLVED_H3_BACKEND} — {BACKEND_INFO['reason']}")
if RESOLVED_H3_BACKEND == 'tela':
    print(f'⚡ Tela 設定：version={TELA_VERSION} | quant={RESOLVED_TELA_QUANT} | plato_key={RESOLVED_PLATO_KEY}')
else:
    print(f'🧩 ComfyUI H3 方案：{RESOLVED_H3_PROFILE}（來源：{H3_PROFILE}）')
print(f'磁碟可用：{free_gb:.1f} GiB | 本次勾選預估需：{required_gb} GiB（含 16 GiB 緩衝：{safe_required_gb} GiB）')

if free_gb < safe_required_gb:
    tips = []
    if INCLUDE_LOCAL_REWRITER:
        tips.append('取消 INCLUDE_LOCAL_REWRITER (-7 GB)')
    if INSTALL_H3_CONTROLNET:
        tips.append('取消 INSTALL_H3_CONTROLNET (-7 GB)')
    if INSTALL_PH3_IMAGE:
        tips.append('取消 INSTALL_PH3_IMAGE (-10 GB)')
    if RESOLVED_H3_BACKEND == 'tela' and RESOLVED_PLATO_KEY != '4b':
        tips.append('開啟 TELA_PLATO_KEY=4b 省文字編碼器空間')
    if RESOLVED_H3_BACKEND == 'comfyui' and RESOLVED_H3_PROFILE == 'toybox_selflift':
        tips.append('改選 H3_PROFILE=prism_lite (-13 GB)')
    if INSTALL_KREA2:
        tips.append('若只跑影片可取消 INSTALL_KREA2 (-18 GB)')
    raise RuntimeError(f'磁碟空間不足（剩 {free_gb:.1f} GiB < 建議 {safe_required_gb} GiB）。建議：' + '、'.join(tips))
print('✅ 硬體與磁碟預算檢查通過！')

try:
    from google.colab import userdata
    token = (userdata.get('HF_TOKEN') or '').strip()
    if token:
        os.environ['HF_TOKEN'] = token
        print('🔑 已載入 HF_TOKEN')
except Exception:
    print('ℹ️ 未設定 HF_TOKEN，將使用匿名下載')

git_sync('https://github.com/Comfy-Org/ComfyUI.git', COMFY)

if not (torch.version.cuda or '').startswith('13'):
    print('⚙️ 安裝 CUDA 13 版 PyTorch（H3 int8 ConvRot 權重需要）...')
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q', 'torch', 'torchvision', 'torchaudio',
         '--index-url', 'https://download.pytorch.org/whl/cu130'],
        check=True,
    )
subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q', '-r', str(COMFY / 'requirements.txt'), 'huggingface_hub', 'hf_xet', 'hf_transfer'],
    check=True,
)

fix_dir = COMFY / 'custom_nodes' / 'colab_userdata_slash_fix'
fix_dir.mkdir(parents=True, exist_ok=True)
(fix_dir / '__init__.py').write_text(SLASH_FIX_SRC, encoding='utf-8')

if RESOLVED_H3_BACKEND == 'comfyui':
    h3_nodes = {
        'ComfyUI-H3-Motion-Context': 'https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context.git',
    }
    if RESOLVED_H3_PROFILE == 'toybox_selflift':
        h3_nodes['minimax-h3-audio-t8'] = 'https://github.com/T8mars/comfyui-minimax-h3-audio-T8.git'
        h3_nodes['comfyui-SelfLift'] = 'https://github.com/facok/comfyui-SelfLift.git'
    for name, url in h3_nodes.items():
        print(f'📦 安裝節點包：{name}')
        git_sync(url, COMFY / 'custom_nodes' / name)

TELA_BIN = str(Path.home() / '.local' / 'bin' / 'tela')
if RESOLVED_H3_BACKEND == 'tela':
    if not Path(TELA_BIN).is_file() and not shutil.which('tela'):
        print(f'⚡ 安裝 sfumato-ai/tela v{TELA_VERSION} 裸機引擎...')
        env_inst = os.environ.copy()
        env_inst['TELA_VERSION'] = TELA_VERSION
        subprocess.run(
            ['bash', '-lc', 'curl -fsSL https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh | sh'],
            check=True,
            env=env_inst,
        )
    if shutil.which('tela'):
        TELA_BIN = shutil.which('tela') or TELA_BIN
    os.environ['TELA_MODELS'] = str(COMFY / 'models')
    os.environ['COMFYUI_MODELS'] = str(COMFY / 'models')
    doc_proc = subprocess.run([TELA_BIN, 'doctor', '--json'], capture_output=True, text=True, check=False)
    print('🩺 tela doctor：', (doc_proc.stdout or doc_proc.stderr).strip()[:400])

GPU_TIER = detect_gpu_tier(GPU_VRAM_GB, gpu_name)
print(f"🚀 GPU 分級：{GPU_TIER['label']} — {GPU_TIER['note']}")
print('✅ 環境與引擎安裝完成！')
"""
        ),
        _code(
            """#@title ② 逐檔下載所選模型（Tela 與 ComfyUI 共用 models/ 目錄，零重複佔硬碟）
SYNC_PERSONA_LORAS = True  #@param {type:"boolean"}
PERSONA_DRIVE_ROOT = "/content/drive/MyDrive/Krea2_AutoPipeline/outputs"  #@param {type:"string"}

import os, shutil, time
from pathlib import Path
from huggingface_hub import hf_hub_download

os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
COMFY = Path('/content/ComfyUI')
HF_TMP = Path('/content/hf_tmp')

from comfy_modular.tela_client import (
    PLATO_KEY_PRESETS,
    TELA_DIT_SPECS,
    TELA_FULL_TEXT_ENCODER_32B,
    TELA_FUN_CONTROLNET_SPEC,
    TELA_SHARED_H3_FILES,
)

# 每個項目為 (repo_id, hf_path, subfolder, repo_type)
FILES = []

if RESOLVED_H3_BACKEND == 'tela':
    dit = TELA_DIT_SPECS[RESOLVED_TELA_QUANT]
    FILES.append((dit['repo_id'], dit['hf_path'], dit['subfolder'], 'model'))
    for repo_id, hf_path, subfolder in TELA_SHARED_H3_FILES:
        FILES.append((repo_id, hf_path, subfolder, 'model'))
    if RESOLVED_PLATO_KEY in PLATO_KEY_PRESETS:
        pk = PLATO_KEY_PRESETS[RESOLVED_PLATO_KEY]
        FILES.append((pk['key_repo_id'], pk['key_hf_path'], 'plato_keys', pk['key_repo_type']))
        FILES.append((pk['encoder_repo_id'], pk['encoder_hf_path'], 'text_encoders', pk['encoder_repo_type']))
    else:
        FILES.append((
            TELA_FULL_TEXT_ENCODER_32B['repo_id'],
            TELA_FULL_TEXT_ENCODER_32B['hf_path'],
            TELA_FULL_TEXT_ENCODER_32B['subfolder'],
            'model',
        ))
else:
    # ComfyUI MiniMax H3 基礎模型（約 37 GB）
    FILES += [
        ('OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM', 'Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors', 'diffusion_models', 'model'),
        ('Comfy-Org/MiniMax-H3', 'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', 'text_encoders', 'model'),
        ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_video_vae_int8_convrot.safetensors', 'vae', 'model'),
        ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_audio_vae_fp32.safetensors', 'vae', 'model'),
    ]
    if RESOLVED_H3_PROFILE == 'toybox_selflift':
        ASSETS = 'dseditor/minimax-h3-studio-assets'
        FILES += [
            ('Comfy-Org/MiniMax-H3', 'loras/pika_h3_flex_ref2va_v1_bf16.safetensors', 'loras', 'model'),
            (ASSETS, 'loras/minimax_h3_turbo_v4_step600_ema_DasiwaREF2VAHybridV1_0_curveproj1025_compat_v001.safetensors', 'loras', 'model'),
            (ASSETS, 'loras/MysticXXX_MMH3-V2.safetensors', 'loras', 'model'),
            (ASSETS, 'loras/H3_Combat_V2.safetensors', 'loras', 'model'),
            (ASSETS, 'loras/Motion_Repair.safetensors', 'loras', 'model'),
            (ASSETS, 'loras/H3_SPEED_slider.safetensors', 'loras', 'model'),
            (ASSETS, 'semantic_bridge/t8_compat/BUNNY_H3_ActionLogic_Bridge_V1_T8_Compat.safetensors', 'semantic_bridge/t8_compat', 'model'),
            (ASSETS, 'latent_upscale_models/minimax_h3_latent_upscaler_3d_fp16_V2.safetensors', 'latent_upscale_models', 'model'),
        ]

if INSTALL_H3_CONTROLNET:
    FILES.append((
        TELA_FUN_CONTROLNET_SPEC['repo_id'],
        TELA_FUN_CONTROLNET_SPEC['hf_path'],
        TELA_FUN_CONTROLNET_SPEC['subfolder'],
        'model',
    ))

if INCLUDE_LOCAL_REWRITER:
    FILES.append(('dseditor/minimax-h3-studio-assets', 'text_encoders/minimax_h3_rewriter_ref2va_qwen3.5_9b_w4a8.safetensors', 'text_encoders', 'model'))

if INSTALL_KREA2:
    FILES += [
        ('Comfy-Org/Krea-2', 'split_files/diffusion_models/krea2_turbo_fp8_scaled.safetensors', 'diffusion_models', 'model'),
        ('Comfy-Org/Krea-2', 'split_files/text_encoders/qwen3vl_4b_fp8_scaled.safetensors', 'text_encoders', 'model'),
        ('Comfy-Org/Krea-2', 'split_files/vae/qwen_image_vae.safetensors', 'vae', 'model'),
    ]

if INSTALL_PH3_IMAGE:
    FILES += [
        ('PrunaAI/P-H3-Image-Comfy', 'loras/p-h3-image_lora_bf16.safetensors', 'loras', 'model'),
        ('PrunaAI/P-H3-Image-Comfy', 'text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors', 'text_encoders', 'model'),
        ('PrunaAI/P-H3-Image-Comfy', 'vae/p-h3-image_vae_int8_convrot.safetensors', 'vae', 'model'),
    ]

t0 = time.time()
for repo_id, hf_path, subfolder, repo_type in FILES:
    target = COMFY / 'models' / subfolder / Path(hf_path).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        print(f'⬇️ 下載 {Path(hf_path).name} ({repo_id}) ...')
        got = Path(hf_hub_download(repo_id=repo_id, filename=hf_path, repo_type=repo_type, local_dir=str(HF_TMP)))
        shutil.move(str(got), str(target))
        shutil.rmtree(HF_TMP, ignore_errors=True)
    free_now = shutil.disk_usage('/content').free / (1024 ** 3)
    print(f'  ✓ {subfolder}/{target.name} ({target.stat().st_size / (1024**3):.2f} GiB) | 剩餘 {free_now:.1f} GiB')

if SYNC_PERSONA_LORAS:
    from google.colab import drive
    if not Path('/content/drive/MyDrive').exists():
        drive.mount('/content/drive')
    lora_dest = COMFY / 'models' / 'loras'
    lora_dest.mkdir(parents=True, exist_ok=True)
    root = Path(PERSONA_DRIVE_ROOT)
    synced = []
    if root.is_dir():
        for src in sorted(root.glob('*/BEST_LORA/*.safetensors')):
            dst = lora_dest / src.name
            if not dst.exists():
                shutil.copy2(str(src), str(dst))
            synced.append(src.name)
    print('🎭 已同步人物 LoRA：', synced or ['(無)'])

if RESOLVED_H3_BACKEND == 'comfyui':
    from comfy_modular.adapters.minimax_h3 import check_h3_profile_files
    missing = check_h3_profile_files(
        COMFY / 'models',
        RESOLVED_H3_PROFILE,
        include_controlnet=INSTALL_H3_CONTROLNET,
    )
    if missing:
        print('⚠️ 下列檔案缺失：', missing)
    else:
        print(f'✅ ComfyUI H3 所有模型檢查齊全（耗時 {(time.time() - t0) / 60:.1f} 分鐘）')
else:
    print(f'✅ Tela H3 模型就緒（quant={RESOLVED_TELA_QUANT}｜plato_key={RESOLVED_PLATO_KEY}｜controlnet={INSTALL_H3_CONTROLNET}｜耗時 {(time.time() - t0) / 60:.1f} 分鐘）')
"""
        ),
        _code(
            """#@title ③ 啟動無頭 ComfyUI 引擎（80GB 卡自動啟用 --highvram ＋ 輸出直寫 Drive）
SAVE_TO_DRIVE = True  #@param {type:"boolean"}
DISABLE_COMFY_COMPILER = False  #@param {type:"boolean"}

import os, subprocess, sys, time, torch, urllib.request
from pathlib import Path

COMFY = Path('/content/ComfyUI')
STUDIO = Path('/content/krea2-persona-studio')
if str(STUDIO) not in sys.path:
    sys.path.insert(0, str(STUDIO))

from comfy_modular import detect_gpu_tier

vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 24.0
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU'
GPU_TIER = detect_gpu_tier(vram_gb, gpu_name)

DATA = Path('/content/krea2_h3_data')
if SAVE_TO_DRIVE:
    from google.colab import drive
    if not Path('/content/drive/MyDrive').exists():
        drive.mount('/content/drive')
    DATA = Path('/content/drive/MyDrive/Krea2_H3_Studio')

OUTPUT_ROOT = DATA / 'output'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

if 'comfy_proc' in globals() and comfy_proc.poll() is None:
    comfy_proc.terminate()
    comfy_proc.wait()

# 啟用 H3 ControlNet 時自動附加 --disable-comfy-compiler，避開 ComfyUI 0.35 首步原生中止（#16230）
extra_flags = list(GPU_TIER['comfy_vram_flags'])
if DISABLE_COMFY_COMPILER or bool(globals().get('INSTALL_H3_CONTROLNET', False)):
    extra_flags.append('--disable-comfy-compiler')

launch_cmd = [
    sys.executable, 'main.py',
    '--listen', '127.0.0.1',
    '--port', '8188',
    '--output-directory', str(OUTPUT_ROOT),
    '--enable-cors-header',
    '--enable-compress-response-body',
    *extra_flags,
]
print('⚙️ ComfyUI 啟動旗標：', extra_flags or ['(標準顯存管理)'])

comfy_log = open('/content/comfyui.log', 'w', encoding='utf-8')
comfy_proc = subprocess.Popen(
    launch_cmd,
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
    raise RuntimeError('ComfyUI 啟動失敗')

os.environ['TELA_MODELS'] = str(COMFY / 'models')
os.environ['COMFYUI_MODELS'] = str(COMFY / 'models')
print(f"🚀 跨模態無頭 ComfyUI 已啟動（{GPU_TIER['label']}｜H3 後端：{RESOLVED_H3_BACKEND}｜輸出：{OUTPUT_ROOT}）")
"""
        ),
        _code(
            """#@title ④ 跨模態流水線：Krea 2 定妝照 → MiniMax H3 說話短片（支援白模/灰模參考 ＋ 防燒點數自動斷線）
PORTRAIT_PROMPT = "k2char, single woman in beige trench coat at an outdoor Parisian cafe during golden hour, medium close-up portrait, 35mm film"  #@param {type:"string"}
VIDEO_PROMPT = "subject_definitions:\\n<Subject 1> is the young woman in <Picture 1>, wearing a beige trench coat.\\nsummary:\\n[reference generation] <Subject 1> smiles warmly at the camera and speaks gently in Chinese.\\ndetailed_description:\\nSingle medium close-up shot with subtle push-in. <Subject 1> speaks clearly in Chinese: <d>[Chinese] (S1) 嗨，今天天氣真好，我們一起喝杯咖啡吧！</d>\\noverall_soundscape:\\nGentle outdoor cafe ambience.\\nnon_diegetic_music:\\nSoft acoustic guitar background."  #@param {type:"string"}
SECONDS = 8  #@param {type:"slider", min:5, max:15, step:1}
#@markdown ### 🧊 選配：3D 白模／灰模／深度參考影片（填 Drive 或本機 .mp4 路徑；留空則純定妝照生片）
CLAY_VIDEO_PATH = ""  #@param {type:"string"}
CLAY_CONTROL_MODE = "off"  #@param ["off", "ref_video", "controlnet_direct", "controlnet_canny"]
CONTROLNET_STRENGTH = 1.0  #@param {type:"slider", min:0.1, max:1.5, step:0.05}
CONTROLNET_END_PERCENT = 0.8  #@param {type:"slider", min:0.3, max:1.0, step:0.05}
#@markdown ### 畫質與步數（選 `auto` 會自動依 L4=480p / A100 40G=720p / A100 80G & H100=1080p）
VIDEO_QUALITY = "auto"  #@param ["auto", "480p (0.4MP)", "720p (0.9MP)", "1080p (1.5MP)", "custom"]
CUSTOM_MP = 0.9  #@param {type:"number"}
FAST_MODE = "auto"  #@param ["auto", "fast", "normal"]
ACTION_INTENSITY = "off"  #@param ["off", "low", "mid", "high"]
#@markdown ### Tela 選配超分放大（僅 Tela 後端生效）
TELA_UPSCALER = "none"  #@param ["none", "relayvsr", "seedvr2"]
SEED = -1  #@param {type:"integer"}
#@markdown ### 🛡️ 高階卡防燒點數開關：跑完存檔後 5 秒自動釋放 Colab GPU 停止計費
AUTO_DISCONNECT_WHEN_DONE = False  #@param {type:"boolean"}

import os, subprocess, sys, time, torch
from pathlib import Path
from IPython.display import Image as _IPyImage, Video as _IPyVideo, display

STUDIO = Path('/content/krea2-persona-studio')
if str(STUDIO) not in sys.path:
    sys.path.insert(0, str(STUDIO))

from comfy_modular import (
    ComfyClient,
    PLATO_KEY_PRESETS,
    TELA_FUN_CONTROLNET_SPEC,
    create_default_compiler,
    detect_gpu_tier,
    resolve_tela_size_from_mp,
    resolve_video_quality,
    run_tela_render_cli,
)
from comfy_modular.adapters.minimax_h3 import check_h3_profile_files

vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 24.0
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU'
tier = detect_gpu_tier(vram_gb, gpu_name)
video_mp, use_fast_mode = resolve_video_quality(
    vram_gb,
    video_quality=VIDEO_QUALITY,
    custom_mp=float(CUSTOM_MP),
    fast_mode_setting=FAST_MODE,
)
# 切到 Tela 後端時，階段 1 完成必釋放 ComfyUI VRAM 避免兩套引擎互搶顯存
free_between = True if RESOLVED_H3_BACKEND == 'tela' else bool(tier['free_between_stages'])
COMFY = Path('/content/ComfyUI')

# --- 階段 1 執行前的前置驗證（避免白跑 Krea 2 浪費 GPU 點數）---
# 注意：MiniMax H3 影格數依 17n+5 對齊（5s=124f / 8s=192f @ 24fps），白模參考片建議匯出 8s/192f 或 17n+5 格數。
use_h3_controlnet = CLAY_CONTROL_MODE in ('controlnet_direct', 'controlnet_canny')
clay_video_file = Path(CLAY_VIDEO_PATH.strip()) if CLAY_VIDEO_PATH.strip() else None
if CLAY_CONTROL_MODE != 'off' and (clay_video_file is None or not clay_video_file.is_file()):
    raise FileNotFoundError(f'已選擇 CLAY_CONTROL_MODE={CLAY_CONTROL_MODE}，但找不到白模影片：{CLAY_VIDEO_PATH!r}')

if use_h3_controlnet:
    cn_patch_path = COMFY / 'models' / 'model_patches' / TELA_FUN_CONTROLNET_SPEC['filename']
    if not cn_patch_path.is_file():
        raise FileNotFoundError(
            f'找不到 H3 Fun ControlNet 權重檔：{cn_patch_path}。'
            '請回到 Cell 1 勾選 INSTALL_H3_CONTROLNET = True 並重跑 Cell 2 下載模型。'
        )

if RESOLVED_H3_BACKEND == 'tela':
    if use_h3_controlnet and RESOLVED_TELA_QUANT != 'int8':
        raise RuntimeError(
            f'Tela H3 ControlNet 必須搭配 INT8 DiT（目前 RESOLVED_TELA_QUANT={RESOLVED_TELA_QUANT!r}）。'
            '請回到 Cell 1 勾選 INSTALL_H3_CONTROLNET = True 並重跑 Cell 1–2（將自動切換 INT8 並下載權重）。'
        )
else:
    missing_h3_files = check_h3_profile_files(
        COMFY / 'models',
        RESOLVED_H3_PROFILE,
        include_controlnet=use_h3_controlnet,
    )
    if missing_h3_files:
        raise FileNotFoundError(
            f'ComfyUI H3 ({RESOLVED_H3_PROFILE}) 缺少必要模型檔：{missing_h3_files}。'
            '請確認 Cell 1 的 H3_BACKEND / H3_PROFILE / INSTALL_H3_CONTROLNET 設定後重跑 Cell 2。'
        )

print(f"🎯 GPU 分級：{tier['label']} | H3 後端：{RESOLVED_H3_BACKEND} | 解析度：{video_mp} MP | 白模模式：{CLAY_CONTROL_MODE} | 階段釋放顯存={free_between}")

compiler = create_default_compiler()
client = ComfyClient('http://127.0.0.1:8188', stats_path=DATA / 'stats.json', enable_ws=True)

def _progress(info):
    print(f"  [{info['stage']}] step {info['step']}/{info['max_steps']} ({info['progress_pct']}%) | ETA ~{info['eta_sec']}s", flush=True)

try:
    loras_found = sorted(p.name for p in (COMFY / 'models' / 'loras').glob('*BEST*.safetensors'))
    char_loras = [{'name': loras_found[0], 'strength': 0.95, 'group': 'character', 'enabled': True}] if loras_found else []
    krea_compiled = compiler.compile({
        'adapter': 'krea2_turbo',
        'task': 't2i',
        'prompt': PORTRAIT_PROMPT,
        'size': {'aspect': '16:9', 'long_side': 1344 if vram_gb >= 36 else 1280},
        'sampler': {'seed': int(SEED), 'steps': 8},
        'modules': {'loras': char_loras},
        'output': {'filename_prefix': 'Krea2_H3/portrait'},
    })
    print('📸 階段 1/2：Krea 2 生成人物定妝照...')
    img_res = client.run_compiled(krea_compiled, out_dir=DATA / 'stage1_images', on_progress=_progress, free_after=free_between)
    portrait_file = img_res.downloaded_paths[0]
    display(_IPyImage(filename=str(portrait_file), width=480))

    resolved_prompt = VIDEO_PROMPT.replace('\\\\n', '\\n')
    if RESOLVED_H3_BACKEND == 'tela':
        tela_size = resolve_tela_size_from_mp(video_mp, '16:9')
        tela_steps = 6 if use_fast_mode else 8
        pk_file = ''
        te_file = ''
        if RESOLVED_PLATO_KEY in PLATO_KEY_PRESETS:
            pk = PLATO_KEY_PRESETS[RESOLVED_PLATO_KEY]
            pk_file = pk['key_filename']
            te_file = pk['encoder_filename']
        stage2_dir = DATA / 'stage2_videos'
        stage2_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = stage2_dir / f'tela_h3_{int(time.time())}.mp4'
        tela_ref_videos = [clay_video_file] if (clay_video_file and CLAY_CONTROL_MODE == 'ref_video') else []
        tela_audio = 'generate' if CLAY_CONTROL_MODE == 'ref_video' else ''
        tela_cn = TELA_FUN_CONTROLNET_SPEC['filename'] if (clay_video_file and use_h3_controlnet) else ''
        if tela_cn and clay_video_file and CLAY_CONTROL_MODE == 'controlnet_canny':
            canny_mp4 = stage2_dir / f'canny_{clay_video_file.stem}.mp4'
            print(f'🔪 使用 ffmpeg 萃取 Canny 邊緣線稿：{clay_video_file.name} -> {canny_mp4.name}')
            subprocess.run(
                [
                    'ffmpeg', '-y', '-i', str(clay_video_file),
                    '-vf', 'edgedetect=low=0.15:high=0.45:mode=wires,format=yuv420p',
                    '-c:v', 'libx264', '-an', str(canny_mp4),
                ],
                check=True,
            )
            tela_cn_vid = canny_mp4
        else:
            tela_cn_vid = clay_video_file if tela_cn else ''
        print(f'⚡ 階段 2/2：Tela 裸機引擎 ({RESOLVED_TELA_QUANT}, plato={RESOLVED_PLATO_KEY}, {tela_size}, {tela_steps} steps, clay={CLAY_CONTROL_MODE}) 生成 {SECONDS} 秒影音短片...')
        t0 = time.time()
        rendered = run_tela_render_cli(
            prompt=resolved_prompt,
            out_path=out_mp4,
            tela_bin=TELA_BIN,
            ref_images=[portrait_file],
            ref_videos=tela_ref_videos,
            audio=tela_audio,
            seconds=float(SECONDS),
            size=tela_size,
            quant=RESOLVED_TELA_QUANT,
            steps=tela_steps,
            seed=int(SEED),
            plato_key=pk_file,
            text_encoder=te_file,
            upscaler=TELA_UPSCALER,
            controlnet=tela_cn,
            control_video=tela_cn_vid,
            control_strength=float(CONTROLNET_STRENGTH),
            control_end=float(CONTROLNET_END_PERCENT),
            models_dir=str(COMFY / 'models'),
            env_extra={'COMFYUI_MODELS': str(COMFY / 'models')},
        )
        print(f'✅ Tela 成品影片（{time.time() - t0:.1f}s）：', rendered)
        display(_IPyVideo(filename=str(rendered), embed=True, width=512))
    else:
        uploaded_ref = client.upload_image(portrait_file)
        h3_inputs = {'images': [{'comfy_name': uploaded_ref, 'role': 'ref'}]}
        h3_modules = {}
        if clay_video_file and CLAY_CONTROL_MODE != 'off':
            uploaded_vid = client.upload_video(clay_video_file)
            if CLAY_CONTROL_MODE == 'ref_video':
                h3_inputs['videos'] = [{'comfy_name': uploaded_vid, 'role': 'ref', 'use_audio': False}]
            else:
                h3_modules['h3_fun_controlnet'] = {
                    'enabled': True,
                    'patch_name': TELA_FUN_CONTROLNET_SPEC['filename'],
                    'control_video': uploaded_vid,
                    'preprocess': 'canny' if CLAY_CONTROL_MODE == 'controlnet_canny' else 'none',
                    'strength': float(CONTROLNET_STRENGTH),
                    'start_percent': 0.0,
                    'end_percent': float(CONTROLNET_END_PERCENT),
                }
        h3_compiled = compiler.compile({
            'adapter': 'minimax_h3',
            'task': 'ref2va',
            'prompt': resolved_prompt,
            'size': {'aspect': '16:9', 'megapixels': video_mp},
            'duration_seconds': float(SECONDS),
            'h3': {'acceleration_profile': RESOLVED_H3_PROFILE, 'intensity': ACTION_INTENSITY},
            'sampler': {'seed': int(SEED), 'fast_mode': use_fast_mode},
            'inputs': h3_inputs,
            'modules': h3_modules,
            'output': {'filename_prefix': 'Krea2_H3/video'},
        })
        print(f'🎬 階段 2/2：ComfyUI MiniMax H3 ({RESOLVED_H3_PROFILE}, {video_mp}MP, clay={CLAY_CONTROL_MODE}) 生成 {SECONDS} 秒影音短片...')
        vid_res = client.run_compiled(h3_compiled, out_dir=DATA / 'stage2_videos', on_progress=_progress, free_after=free_between)
        for p in vid_res.downloaded_paths:
            print('✅ 成品影片：', p)
            display(_IPyVideo(filename=str(p), embed=True, width=512))
finally:
    client.close()

if AUTO_DISCONNECT_WHEN_DONE:
    print('🛡️ AUTO_DISCONNECT_WHEN_DONE 已開啟：等待 5 秒確保 Drive 寫入完成後自動釋放 GPU...')
    time.sleep(5)
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as exc:
        print('ℹ️ 非 Colab 環境或斷線失敗：', exc)
"""
        ),
        _code(
            """#@title ⑤ 雙軌工作站：開啟 Toybox 風格 Web 控制台（8190）＋ 啟動 Drive AI 背景監聽
ENABLE_DRIVE_AGENT = True  #@param {type:"boolean"}
WEB_PORT = 8190  #@param {type:"integer"}

import sys, threading
from pathlib import Path

STUDIO = Path('/content/krea2-persona-studio')
if str(STUDIO) not in sys.path:
    sys.path.insert(0, str(STUDIO))

from comfy_modular.web_server import StudioBackend, make_http_server

COMFY = Path('/content/ComfyUI')
SHARED_GPU_LOCK = threading.Lock()

if 'studio_httpd' in globals():
    try:
        studio_httpd.shutdown()
        studio_httpd.server_close()
    except Exception:
        pass

studio_backend = StudioBackend(
    comfy_url='http://127.0.0.1:8188',
    data_dir=DATA,
    loras_dir=COMFY / 'models' / 'loras',
    model_patches_dir=COMFY / 'models' / 'model_patches',
    gpu_lock=SHARED_GPU_LOCK,
    enable_ws=True,
)
studio_httpd = make_http_server(studio_backend, host='127.0.0.1', port=int(WEB_PORT))
threading.Thread(target=studio_httpd.serve_forever, daemon=True, name='modular-web-console').start()
print(f'🌐 Modular ComfyUI Web Console 已啟動（127.0.0.1:{WEB_PORT}）')
if globals().get('RESOLVED_H3_BACKEND') == 'tela':
    print(
        "ℹ️ 注意：目前 Cell 1 的 H3 後端為 Tela，而 Web 控制台底層是驅動 ComfyUI（Krea 2 / P-H3 生圖不受影響）。"
        "若要在 Web 控制台內執行 MiniMax H3 影片任務，請回到 Cell 1 設定 H3_BACKEND='comfyui' 並重跑 Cell 1–3。"
    )

if ENABLE_DRIVE_AGENT:
    from pipeline.agent_worker import DriveAgentWorker
    if 'drive_worker' in globals():
        try:
            drive_worker.stop()
        except Exception:
            pass
    drive_worker = DriveAgentWorker(
        gpu_lock=SHARED_GPU_LOCK,
        scan_loras_fn=lambda: [{'name': n, 'path': str(COMFY / 'models' / 'loras' / n)} for n in studio_backend.scan_loras()],
        queue_root='/content/drive/MyDrive/Krea2_AutoPipeline/agent_queue',
        output_dir=str(DATA / 'agent_outputs'),
        comfy_url='http://127.0.0.1:8188',
    )
    drive_worker.start()

from google.colab import output
output.serve_kernel_port_as_window(int(WEB_PORT), anchor_text='🧩 開啟 Modular ComfyUI Web 控制台')
"""
        ),
    ]


def _write_notebook(path: Path, cells: List[Dict[str, Any]]) -> Path:
    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            compile(cell["source"], f"{path.name}:cell_{idx}", "exec")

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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[OK] Built {path.relative_to(ROOT)} ({len(cells)} cells, syntax verified)")
    return path


def build_all() -> List[Path]:
    slash_fix_src = SLASH_FIX_PATH.read_text(encoding="utf-8")
    built = [
        _write_notebook(OUTPUT_NOTEBOOK_KREA2, build_krea2_modular_cells(slash_fix_src)),
        _write_notebook(OUTPUT_NOTEBOOK_STUDIO, build_krea2_h3_studio_cells(slash_fix_src)),
    ]
    return built


if __name__ == "__main__":
    build_all()

