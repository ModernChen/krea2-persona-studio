const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');
const JSZip = require('jszip');

const ROOT_DIR = path.resolve(__dirname, '..', '..');

function sanitizeSlug(str, fallback) {
  const cleaned = String(str || '')
    .trim()
    .replace(/[^a-zA-Z0-9_-]/g, '_')
    .replace(/_+/g, '_')
    .replace(/^_|_$/g, '');
  return cleaned || fallback;
}

function normalizePackParams(input = {}) {
  return {
    projectName: sanitizeSlug(input.projectName, 'my_krea2_portrait_v1'),
    triggerWord: sanitizeSlug(input.triggerWord, 'k2char'),
    subject: ['woman', 'man', 'person'].includes(input.subject) ? input.subject : 'person',
    trainSteps: Math.max(250, Math.min(6000, parseInt(input.trainSteps, 10) || 1500)),
    loraRank: [16, 32, 64].includes(parseInt(input.loraRank, 10)) ? parseInt(input.loraRank, 10) : 32,
  };
}

function buildPipelineConfigJson(params) {
  return {
    project_name: params.projectName,
    trigger_word: params.triggerWord,
    gender_or_subject: params.subject,
    drive_input_dir: '/content/drive/MyDrive/Krea2_AutoPipeline/input_photos',
    drive_output_root: '/content/drive/MyDrive/Krea2_AutoPipeline/outputs',
    comfyui_lora_drive_dir: '',
    enable_auto_character_gen: false,
    gemini_image_model: 'gemini-nano-banana-3',
    auto_gen_num_images: 16,
    auto_upscale_lowres: true,
    upscale_min_short_side: 1024,
    run_auto_caption: true,
    overwrite_existing_captions: false,
    train_steps: params.trainSteps,
    save_every_steps: 250,
    lora_rank: params.loraRank,
    learning_rate: 0.0001,
    enable_dop: true,
    run_turbo_eval: true,
    enable_insightface_scoring: true,
    eval_lora_weight: 1.0,
    eval_seed: 42,
    max_ckpts_to_eval: 5,
    auto_disconnect_when_done: false,
  };
}

function customizeRunnerNotebook(rawText, params) {
  let nb;
  try {
    nb = JSON.parse(rawText);
  } catch {
    return rawText;
  }

  const replacements = [
    [/PROJECT_NAME = ".*?"/, `PROJECT_NAME = "${params.projectName}"`],
    [/TRIGGER_WORD = ".*?"/, `TRIGGER_WORD = "${params.triggerWord}"`],
    [/GENDER_OR_SUBJECT = ".*?"/, `GENDER_OR_SUBJECT = "${params.subject}"`],
    [/TRAIN_STEPS = \d+/, `TRAIN_STEPS = ${params.trainSteps}`],
    [/LORA_RANK = \d+/, `LORA_RANK = ${params.loraRank}`],
  ];

  for (const cell of nb.cells || []) {
    if (cell.cell_type !== 'code' || !Array.isArray(cell.source)) continue;
    cell.source = cell.source.map((line) => {
      let out = line;
      for (const [pattern, replacement] of replacements) {
        out = out.replace(pattern, replacement);
      }
      return out;
    });
  }

  return JSON.stringify(nb, null, 2);
}

function customizeComfyWorkflow(rawText, params) {
  let wf;
  try {
    wf = JSON.parse(rawText);
  } catch {
    return rawText;
  }

  for (const node of wf.nodes || []) {
    if (node.type === 'LoraLoaderModelOnly' && Array.isArray(node.widgets_values)) {
      node.widgets_values[0] = `${params.projectName}_BEST.safetensors`;
    }
    if (node.type === 'CLIPTextEncode' && Array.isArray(node.widgets_values) && typeof node.widgets_values[0] === 'string') {
      node.widgets_values[0] = `${params.triggerWord}, single ${params.subject}, wearing a beige trench coat at an outdoor Parisian coffee shop during golden hour, candid 35mm film portrait, natural skin texture, shallow depth of field`;
    }
  }
  return JSON.stringify(wf, null, 2);
}

function buildModularTaskSpec(params) {
  return {
    adapter: 'krea2_turbo',
    task: 't2i',
    prompt: `${params.triggerWord}, single ${params.subject}, wearing a beige trench coat at an outdoor Parisian coffee shop during golden hour, candid 35mm film portrait, natural skin texture, shallow depth of field`,
    negative_prompt: '',
    size: { aspect: '3:4', long_side: 1344 },
    sampler: { seed: 42, steps: 8, cfg: 1.0, sampler_name: 'euler', scheduler: 'simple' },
    modules: {
      loras: [
        {
          name: `${params.projectName}_BEST.safetensors`,
          strength: 0.95,
          group: 'character',
          enabled: true,
        },
      ],
      krea2_nag: { enabled: false, phi: 4.0, tau: 2.5, alpha: 0.25 },
      krea2_controlnet: { enabled: false, control_type: 'pose', lora_name: '', image: '', strength: 1.0 },
      krea2_style: { enabled: false, image: '', mode: 'recommended', style_strength: 1.0 },
      krea2_edit: { enabled: false, backend: 'krea2edit', images: [] },
      upscale: { enabled: false, model: '4x-UltraSharp.pth', scale: 2.0, refine: false },
      rewriter: { enabled: false, provider: 'local' },
    },
    output: {
      filename_prefix: `${params.projectName}_Krea2`,
      export_ui_json: true,
    },
  };
}

function compileModularUiWorkflow(taskSpec) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'krea2-pack-'));
  const specFile = path.join(tmpDir, 'spec.json');
  const uiFile = path.join(tmpDir, 'workflow_ui.json');
  try {
    fs.writeFileSync(specFile, JSON.stringify(taskSpec, null, 2), 'utf8');
    execFileSync(
      'python3',
      ['-m', 'comfy_modular.cli', 'compile', specFile, '--out-ui', uiFile],
      { cwd: ROOT_DIR, stdio: 'pipe', timeout: 10000 }
    );
    if (fs.existsSync(uiFile)) {
      return fs.readFileSync(uiFile, 'utf8');
    }
    return null;
  } catch {
    // Graceful fallback when running in a minimal Node-only container without python3
    return null;
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function addDirectoryToZip(zipFolder, dirPath) {
  if (!fs.existsSync(dirPath)) return;
  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
    if (entry.name === '__pycache__' || entry.name.endsWith('.pyc')) continue;
    const fullPath = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      addDirectoryToZip(zipFolder.folder(entry.name), fullPath);
    } else if (entry.isFile()) {
      zipFolder.file(entry.name, fs.readFileSync(fullPath));
    }
  }
}

async function buildTrainingPackZip({ projectName, triggerWord, subject, trainSteps, loraRank, images }) {
  const params = normalizePackParams({ projectName, triggerWord, subject, trainSteps, loraRank });
  const zip = new JSZip();

  // 1. Curated training photos
  const photoFolder = zip.folder('input_photos');
  images.forEach((item, index) => {
    const rawData = String(item.dataUrl || item.base64 || '');
    const base64Body = rawData.includes(',') ? rawData.split(',').pop() : rawData;
    const mime = String(item.mimeType || 'image/jpeg').toLowerCase();
    const ext = mime.includes('png') ? 'png' : mime.includes('webp') ? 'webp' : 'jpg';
    const idxStr = String(index + 1).padStart(3, '0');
    const labelSlug = sanitizeSlug(item.category || 'shot', 'shot');
    photoFolder.file(`${idxStr}_${labelSlug}.${ext}`, base64Body, { base64: true });
  });

  // 2. Structured pipeline config.json
  const configObj = buildPipelineConfigJson(params);
  zip.file('config.json', JSON.stringify(configObj, null, 2));

  // 3. Bundled modular Python pipeline/ & comfy_modular/ packages (offline fallback alongside GitHub auto-pull)
  const pipelineDir = path.join(ROOT_DIR, 'pipeline');
  addDirectoryToZip(zip.folder('pipeline'), pipelineDir);
  const modularDir = path.join(ROOT_DIR, 'comfy_modular');
  if (fs.existsSync(modularDir)) {
    addDirectoryToZip(zip.folder('comfy_modular'), modularDir);
  }

  // 4. Thin modular Colab Runner Notebook
  const nbPath = path.join(ROOT_DIR, 'notebooks', 'Krea2_Runner.ipynb');
  if (fs.existsSync(nbPath)) {
    const nbRaw = fs.readFileSync(nbPath, 'utf8');
    zip.file(`${params.projectName}_Colab_Runner.ipynb`, customizeRunnerNotebook(nbRaw, params));
  }

  // 5. Modular TaskSpec + Pre-configured ComfyUI Turbo UI Workflow (auto-layout via comfy_modular)
  const taskSpec = buildModularTaskSpec(params);
  zip.file(`${params.projectName}_TaskSpec.json`, JSON.stringify(taskSpec, null, 2));

  const modularUiJson = compileModularUiWorkflow(taskSpec);
  if (modularUiJson) {
    zip.file(`${params.projectName}_ComfyUI_Krea2_Turbo.json`, modularUiJson);
  } else {
    const wfPath = path.join(ROOT_DIR, 'workflows', 'ComfyUI_Krea2_Turbo_LoRA_Workflow.json');
    if (fs.existsSync(wfPath)) {
      const wfRaw = fs.readFileSync(wfPath, 'utf8');
      zip.file(`${params.projectName}_ComfyUI_Krea2_Turbo.json`, customizeComfyWorkflow(wfRaw, params));
    }
  }

  // 6. Localized README
  const readme = [
    `=== ${params.projectName} — Krea 2 人物 LoRA 模組化自動訓練包 ===`,
    '',
    `專案名稱 (PROJECT_NAME)：${params.projectName}`,
    `觸發詞 (TRIGGER_WORD)：${params.triggerWord}`,
    `主體類型 (GENDER_OR_SUBJECT)：${params.subject}`,
    `訓練步數 (TRAIN_STEPS)：${params.trainSteps} / LoRA Rank：${params.loraRank}`,
    `已封裝照片數量：${images.length} 張`,
    '',
    '【封裝內容（已模組化）】',
    '- input_photos/                          已挑選核准的人物訓練素材',
    '- config.json                            結構化訓練參數檔（Colab 引擎直接讀取）',
    '- pipeline/                              獨立 Python 訓練引擎（前處理、放大、打標、訓練、驗收）',
    '- comfy_modular/                         模組化 ComfyUI 積木編譯與執行引擎',
    `- ${params.projectName}_Colab_Runner.ipynb      極簡版 Colab 執行器（自動同步 GitHub 最新引擎）`,
    `- ${params.projectName}_TaskSpec.json           模組化任務規格檔（可自由開關 LoRA/NAG/ControlNet/Style/Edit/Upscale）`,
    `- ${params.projectName}_ComfyUI_Krea2_Turbo.json  自動排版含分群框的 ComfyUI 8 步極速出圖工作流`,
    '',
    '【只要 3 步完成訓練與出圖】',
    '1. 將解壓後的 input_photos/ 內所有照片上傳到 Google Drive：',
    '   MyDrive/Krea2_AutoPipeline/input_photos/',
    '   （選配：也可將 config.json 放到 MyDrive/Krea2_AutoPipeline/config.json）',
    '',
    `2. 打開 Google Colab，上傳 ${params.projectName}_Colab_Runner.ipynb`,
    '   - 確認左側密鑰 (Secrets) 已填入 HF_TOKEN（須先於 Hugging Face 同意 krea/Krea-2-Raw 與 Krea-2-Turbo 條款）',
    '   - 右上角選 A100 GPU（或 L4 GPU）→ 點選「執行階段 → 全部執行」',
    '   - 預設會自動從 GitHub (ModernChen/krea2-persona-studio) 拉取最新 pipeline/ 引擎執行，並支援只重跑單一階段（preprocess / caption / train / eval）',
    '',
    `3. 打開 ComfyUI，將冠軍檔 (${params.projectName}_BEST.safetensors) 放進 models/loras/，`,
    `   再把 ${params.projectName}_ComfyUI_Krea2_Turbo.json 拖進畫布即可 8 步出圖！`,
    '',
  ].join('\n');

  zip.file('使用說明_README.txt', readme);

  const buffer = await zip.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE' });
  return { buffer, filename: `${params.projectName}_training_pack.zip`, params };
}

module.exports = {
  sanitizeSlug,
  normalizePackParams,
  buildPipelineConfigJson,
  buildTrainingPackZip,
};
