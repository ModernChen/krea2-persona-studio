const DEFAULT_SHOTS = [
  // 7 Close-up shots (~44%)
  {
    id: 'shot_01',
    title: '正面自然窗光特寫',
    category: 'closeup',
    enabled: true,
    prompt: 'close-up front-facing portrait, neutral relaxed expression, soft natural window light, blurred indoor room background, 85mm lens candid photo',
  },
  {
    id: 'shot_02',
    title: '45度微側微笑特寫',
    category: 'closeup',
    enabled: true,
    prompt: 'close-up 3/4 angle portrait looking slightly off-camera, gentle natural smile, warm afternoon sunlight, bokeh street background, 35mm film photography',
  },
  {
    id: 'shot_03',
    title: '側臉輪廓自然光特寫',
    category: 'closeup',
    enabled: true,
    prompt: 'close-up side-profile portrait, calm expression, soft overcast outdoor daylight, park trees softly blurred behind, sharp natural skin detail',
  },
  {
    id: 'shot_04',
    title: '咖啡廳暖光特寫',
    category: 'closeup',
    enabled: true,
    prompt: 'close-up portrait wearing casual gray crew-neck t-shirt, soft smile, modern cafe interior background, warm ambient light, authentic candid shot',
  },
  {
    id: 'shot_05',
    title: '傍晚藍調窗邊特寫',
    category: 'closeup',
    enabled: true,
    prompt: 'close-up portrait in cool blue twilight light near a city window, calm natural gaze, realistic skin pores and hair strands, shallow depth of field',
  },
  {
    id: 'shot_06',
    title: '戶外陽光開朗大笑特寫',
    category: 'closeup',
    enabled: true,
    prompt: 'close-up slightly low-angle portrait, laughing naturally, bright sunny outdoor plaza, crisp natural shadows, documentary photography style',
  },
  {
    id: 'shot_07',
    title: '極簡素牆針織衫特寫',
    category: 'closeup',
    enabled: true,
    prompt: 'close-up portrait wearing beige knit sweater, neutral relaxed expression, minimalist bright concrete studio wall, soft diffused daylight',
  },
  // 5 Half-body shots (~31%)
  {
    id: 'shot_08',
    title: '街頭牛仔外套半身',
    category: 'halfbody',
    enabled: true,
    prompt: 'half-body shot wearing denim jacket over white tee, standing on a city pedestrian crosswalk, cloudy natural daylight, 50mm lens candid photo',
  },
  {
    id: 'shot_09',
    title: '窗邊書桌亞麻襯衫半身',
    category: 'halfbody',
    enabled: true,
    prompt: 'half-body shot wearing olive linen shirt, sitting at a wooden table by a sunlit window, relaxed natural posture, warm organic lighting',
  },
  {
    id: 'shot_10',
    title: '都會西裝外套半身',
    category: 'halfbody',
    enabled: true,
    prompt: 'half-body shot wearing dark navy blazer, subtle confident smile, modern glass lobby background, soft diffused daylight, editorial portrait',
  },
  {
    id: 'shot_11',
    title: '海濱夕陽回眸半身',
    category: 'halfbody',
    enabled: true,
    prompt: 'half-body shot wearing sporty zip-up jacket, looking back over shoulder naturally, windy seaside boardwalk at golden hour sunset',
  },
  {
    id: 'shot_12',
    title: '書店高領毛衣半身',
    category: 'halfbody',
    enabled: true,
    prompt: 'half-body shot wearing black turtleneck sweater, holding a ceramic coffee cup, cozy warm bookstore aisle softly blurred behind',
  },
  // 4 Full-body shots (25%)
  {
    id: 'shot_13',
    title: '城市街景風衣全身',
    category: 'fullbody',
    enabled: true,
    prompt: 'full-body candid shot standing naturally on a city sidewalk, wearing casual beige trench coat, jeans and white sneakers, head to toe proportions visible',
  },
  {
    id: 'shot_14',
    title: '公園樹蔭漫步全身',
    category: 'fullbody',
    enabled: true,
    prompt: 'full-body shot walking naturally along an urban park pathway, wearing light summer shirt and tailored trousers, dappled sunlight through trees',
  },
  {
    id: 'shot_15',
    title: '戶外階梯休閒全身',
    category: 'fullbody',
    enabled: true,
    prompt: 'full-body shot standing near an outdoor concrete staircase, wearing minimalist streetwear jacket and sneakers, overcast soft daylight, 35mm photography',
  },
  {
    id: 'shot_16',
    title: '美術館極簡空間全身',
    category: 'fullbody',
    enabled: true,
    prompt: 'full-body shot standing in a bright minimalist art gallery space, wearing smart-casual outfit, balanced architectural natural lighting',
  },
];

const CATEGORY_LABELS = {
  closeup: '特寫',
  halfbody: '半身',
  fullbody: '全身',
  uploaded: '本機匯入',
};

const PRICE_MAP = {
  'gemini-nano-banana-3': { '1K': 0.0336, '2K': 0.0504 },
  'gemini-nano-banana-2.1': { '1K': 0.0336, '2K': 0.0504 },
  'gemini-3-pro-image': { '1K': 0.134, '2K': 0.134 },
};

const DEFAULT_CHARACTER_PROMPT =
  'A 25-year-old Taiwanese woman with natural soft features, shoulder-length dark brown hair, warm expressive eyes, subtle freckles, authentic realistic skin texture, candid natural photography look';

function createDefaultShots() {
  return DEFAULT_SHOTS.map((s) => ({
    ...s,
    status: 'idle', // idle | loading | done | error
    dataUrl: null,
    mimeType: 'image/png',
    width: 0,
    height: 0,
    approved: false,
    error: '',
  }));
}

const state = {
  anchor: null, // { dataUrl, mimeType, width, height }
  shots: createDefaultShots(),
  filter: 'all',
  batchRunning: false,
  cancelBatch: false,
  isHydrating: false,
  compareTarget: null, // { kind: 'anchor' | 'shot', shotId?, origDataUrl, origMime, origW, origH, enhancedDataUrl, enhancedMime, enhancedW, enhancedH }
};

// DOM Elements
const $ = (id) => document.getElementById(id);
const autosaveBadge = $('autosaveBadge');
const autosaveText = $('autosaveText');
const apiKeyInput = $('apiKeyInput');
const toggleKeyBtn = $('toggleKeyBtn');
const modelSelect = $('modelSelect');
const sizeSelect = $('sizeSelect');
const ratioSelect = $('ratioSelect');
const testApiBtn = $('testApiBtn');
const apiStatusText = $('apiStatusText');

const anchorDropzone = $('anchorDropzone');
const anchorImg = $('anchorImg');
const anchorResBadge = $('anchorResBadge');
const anchorPlaceholder = $('anchorPlaceholder');
const anchorFileInput = $('anchorFileInput');
const uploadAnchorBtn = $('uploadAnchorBtn');
const frontalizeAnchorBtn = $('frontalizeAnchorBtn');
const enhanceAnchorBtn = $('enhanceAnchorBtn');
const clearAnchorBtn = $('clearAnchorBtn');
const includeAnchorCheck = $('includeAnchorCheck');
const characterPromptInput = $('characterPromptInput');
const genAnchorBtn = $('genAnchorBtn');

const projectNameInput = $('projectNameInput');
const triggerWordInput = $('triggerWordInput');
const subjectSelect = $('subjectSelect');
const stepsInput = $('stepsInput');
const rankSelect = $('rankSelect');

const saveProjectFileBtn = $('saveProjectFileBtn');
const loadProjectFileBtn = $('loadProjectFileBtn');
const loadProjectFileInput = $('loadProjectFileInput');
const resetWorkspaceBtn = $('resetWorkspaceBtn');

const shotsGrid = $('shotsGrid');
const runBatchBtn = $('runBatchBtn');
const stopBatchBtn = $('stopBatchBtn');
const exportPackBtn = $('exportPackBtn');
const addShotBtn = $('addShotBtn');
const addExtraPhotosBtn = $('addExtraPhotosBtn');
const extraPhotosInput = $('extraPhotosInput');

const batchProgressWrap = $('batchProgressWrap');
const batchProgressText = $('batchProgressText');
const batchProgressCount = $('batchProgressCount');
const batchProgressBar = $('batchProgressBar');
const toastBanner = $('toastBanner');

const lightboxModal = $('lightboxModal');
const modalImg = $('modalImg');
const modalTitle = $('modalTitle');
const modalPrompt = $('modalPrompt');
const closeModalBtn = $('closeModalBtn');

const compareModal = $('compareModal');
const compareTitle = $('compareTitle');
const compareSubtitle = $('compareSubtitle');
const compareBeforeDim = $('compareBeforeDim');
const compareAfterLabel = $('compareAfterLabel');
const compareAfterDim = $('compareAfterDim');
const compareBeforeImg = $('compareBeforeImg');
const compareAfterImg = $('compareAfterImg');
const compareSpinner = $('compareSpinner');
const compareSpinnerText = $('compareSpinnerText');
const closeCompareBtn = $('closeCompareBtn');
const compareKeepOrigBtn = $('compareKeepOrigBtn');
const compareRetryBtn = $('compareRetryBtn');
const compareApplyBtn = $('compareApplyBtn');

function getImageDimensions(dataUrl) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve({ width: img.naturalWidth || 0, height: img.naturalHeight || 0 });
    img.onerror = () => resolve({ width: 0, height: 0 });
    img.src = dataUrl;
  });
}

function closestAspectRatio(w, h) {
  if (!w || !h) return '1:1';
  const r = w / h;
  const candidates = [
    ['1:1', 1.0],
    ['3:4', 0.75],
    ['4:3', 1.3333],
    ['9:16', 0.5625],
    ['16:9', 1.7778],
  ];
  let best = '1:1';
  let minDiff = Infinity;
  for (const [label, val] of candidates) {
    const diff = Math.abs(r - val);
    if (diff < minDiff) {
      minDiff = diff;
      best = label;
    }
  }
  return best;
}

function formatResBadge(w, h) {
  if (!w || !h) return null;
  const shortSide = Math.min(w, h);
  if (shortSide < 768) {
    return { text: `${w}×${h} · 偏小建議修復`, cls: 'low' };
  }
  if (shortSide >= 1400) {
    return { text: `${w}×${h} · 2K HD`, cls: 'hd' };
  }
  return { text: `${w}×${h}`, cls: '' };
}

// Restore API key from sessionStorage only (auto-clears when tab closes)
const savedSessionKey = sessionStorage.getItem('persona_studio_gemini_key');
if (savedSessionKey) apiKeyInput.value = savedSessionKey;

apiKeyInput.addEventListener('input', () => {
  sessionStorage.setItem('persona_studio_gemini_key', apiKeyInput.value.trim());
});

toggleKeyBtn.addEventListener('click', () => {
  const isPwd = apiKeyInput.type === 'password';
  apiKeyInput.type = isPwd ? 'text' : 'password';
  toggleKeyBtn.textContent = isPwd ? '隱藏' : '顯示';
});

function showToast(msg, type = 'error') {
  toastBanner.textContent = msg;
  toastBanner.className = `toast ${type}`;
  toastBanner.classList.remove('hidden');
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toastBanner.classList.add('hidden'), 6500);
}

function getApprovedImages() {
  const list = [];
  if (state.anchor && includeAnchorCheck.checked) {
    list.push({
      category: 'anchor_closeup',
      dataUrl: state.anchor.dataUrl,
      mimeType: state.anchor.mimeType,
    });
  }
  for (const s of state.shots) {
    if (s.approved && s.dataUrl) {
      list.push({
        category: s.category,
        dataUrl: s.dataUrl,
        mimeType: s.mimeType,
      });
    }
  }
  return list;
}

function updateMetrics() {
  const enabledPending = state.shots.filter((s) => s.enabled && !s.dataUrl).length;
  const enabledDone = state.shots.filter((s) => s.enabled && !!s.dataUrl).length;
  const enabledAll = state.shots.filter((s) => s.enabled).length;
  const approvedImages = getApprovedImages();
  const approvedShotsCount = state.shots.filter((s) => s.approved && s.dataUrl).length;

  const model = modelSelect.value;
  const size = sizeSelect.value;
  const unitPrice = PRICE_MAP[model]?.[size] ?? 0.0336;
  const targetCount = enabledPending > 0 ? enabledPending : enabledAll;
  const est = (targetCount * unitPrice).toFixed(2);

  $('approvedCountMetric').textContent = `${approvedImages.length} 張`;
  $('costEstimateMetric').textContent = `~$${est}`;
  $('countAll').textContent = state.shots.length;
  $('countCloseup').textContent = state.shots.filter((s) => s.category === 'closeup').length;
  $('countHalfbody').textContent = state.shots.filter((s) => s.category === 'halfbody').length;
  $('countFullbody').textContent = state.shots.filter((s) => s.category === 'fullbody').length;
  $('countApproved').textContent = approvedShotsCount;

  if (enabledDone > 0 && enabledPending > 0) {
    runBatchBtn.textContent = `🚀 繼續生成剩餘 ${enabledPending} 張鏡頭`;
  } else if (enabledDone > 0 && enabledPending === 0) {
    runBatchBtn.textContent = `↻ 重新生成全部 ${enabledDone} 張鏡頭`;
  } else {
    runBatchBtn.textContent = '🚀 一鍵批次生成全部鏡頭';
  }

  exportPackBtn.disabled = approvedImages.length === 0;
  if (loadProjectFileBtn) loadProjectFileBtn.disabled = state.batchRunning;
  if (resetWorkspaceBtn) resetWorkspaceBtn.disabled = state.batchRunning;
}

async function setAnchor(dataUrl, mimeType = 'image/jpeg', { skipSave = false } = {}) {
  const { width, height } = await getImageDimensions(dataUrl);
  state.anchor = { dataUrl, mimeType, width, height };
  anchorImg.src = dataUrl;
  anchorImg.classList.remove('hidden');
  anchorPlaceholder.classList.add('hidden');
  anchorDropzone.classList.remove('empty');
  clearAnchorBtn.disabled = false;
  frontalizeAnchorBtn.disabled = false;
  enhanceAnchorBtn.disabled = false;

  const badge = formatResBadge(width, height);
  if (badge) {
    anchorResBadge.textContent = badge.text;
    anchorResBadge.className = `res-badge ${badge.cls}`;
    anchorResBadge.classList.remove('hidden');
  } else {
    anchorResBadge.classList.add('hidden');
  }
  updateMetrics();
  if (!skipSave) scheduleAutosave(true);
}

function clearAnchor({ skipSave = false } = {}) {
  state.anchor = null;
  anchorImg.src = '';
  anchorImg.classList.add('hidden');
  anchorResBadge.classList.add('hidden');
  anchorPlaceholder.classList.remove('hidden');
  anchorDropzone.classList.add('empty');
  clearAnchorBtn.disabled = true;
  frontalizeAnchorBtn.disabled = true;
  enhanceAnchorBtn.disabled = true;
  updateMetrics();
  if (!skipSave) scheduleAutosave(true);
}

function readImageFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({ dataUrl: reader.result, mimeType: file.type || 'image/jpeg' });
    reader.onerror = () => reject(new Error('讀取圖片失敗'));
    reader.readAsDataURL(file);
  });
}

uploadAnchorBtn.addEventListener('click', () => anchorFileInput.click());
frontalizeAnchorBtn.addEventListener('click', () => {
  if (state.anchor) {
    openEnhanceCompare({ kind: 'anchor', mode: 'frontalize' });
  }
});
enhanceAnchorBtn.addEventListener('click', () => {
  if (state.anchor) {
    openEnhanceCompare({ kind: 'anchor', mode: 'enhance' });
  }
});
anchorDropzone.addEventListener('click', () => {
  if (state.anchor) {
    openLightbox(state.anchor.dataUrl, '基準定妝臉（Anchor Face）', characterPromptInput.value);
  } else {
    anchorFileInput.click();
  }
});

anchorDropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  anchorDropzone.classList.add('dragover');
});
anchorDropzone.addEventListener('dragleave', () => anchorDropzone.classList.remove('dragover'));
anchorDropzone.addEventListener('drop', async (e) => {
  e.preventDefault();
  anchorDropzone.classList.remove('dragover');
  const file = e.dataTransfer?.files?.[0];
  if (file && file.type.startsWith('image/')) {
    const res = await readImageFile(file);
    await setAnchor(res.dataUrl, res.mimeType);
  }
});

anchorFileInput.addEventListener('change', async () => {
  const file = anchorFileInput.files?.[0];
  if (!file) return;
  const res = await readImageFile(file);
  await setAnchor(res.dataUrl, res.mimeType);
  anchorFileInput.value = '';
});

clearAnchorBtn.addEventListener('click', () => clearAnchor());
includeAnchorCheck.addEventListener('change', () => {
  updateMetrics();
  scheduleAutosave(false);
});
modelSelect.addEventListener('change', () => {
  updateMetrics();
  scheduleAutosave(false);
});
sizeSelect.addEventListener('change', () => {
  updateMetrics();
  scheduleAutosave(false);
});
ratioSelect.addEventListener('change', () => scheduleAutosave(false));
characterPromptInput.addEventListener('input', () => scheduleAutosave(false));
projectNameInput.addEventListener('input', () => scheduleAutosave(false));
triggerWordInput.addEventListener('input', () => scheduleAutosave(false));
subjectSelect.addEventListener('change', () => scheduleAutosave(false));
stepsInput.addEventListener('input', () => scheduleAutosave(false));
rankSelect.addEventListener('change', () => scheduleAutosave(false));

async function callGenerateImage({ prompt, useAnchor = false }) {
  const apiKey = apiKeyInput.value.trim();
  if (!apiKey) {
    throw new Error('請先在左上角填入 Gemini API Key。');
  }

  const payload = {
    apiKey,
    model: modelSelect.value,
    prompt,
    aspectRatio: ratioSelect.value,
    imageSize: sizeSelect.value,
  };

  if (useAnchor && state.anchor) {
    payload.anchorBase64 = state.anchor.dataUrl;
    payload.anchorMimeType = state.anchor.mimeType;
  }

  const res = await fetch('/api/generate-image', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `API 請求失敗 (${res.status})`);
  }
  return {
    dataUrl: `data:${data.mimeType};base64,${data.imageBase64}`,
    mimeType: data.mimeType,
  };
}

async function callEnhanceImage({ dataUrl, mimeType, width, height }) {
  const apiKey = apiKeyInput.value.trim();
  if (!apiKey) {
    throw new Error('請先在左上角填入 Gemini API Key 才能使用 2K 高清修復。');
  }
  const res = await fetch('/api/enhance-image', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      apiKey,
      model: modelSelect.value,
      imageBase64: dataUrl,
      mimeType,
      aspectRatio: closestAspectRatio(width, height),
      targetSize: '2K',
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `高清修復失敗 (${res.status})`);
  }
  const outUrl = `data:${data.mimeType};base64,${data.imageBase64}`;
  const dims = await getImageDimensions(outUrl);
  return { dataUrl: outUrl, mimeType: data.mimeType, width: dims.width, height: dims.height };
}

async function callFrontalizeAnchor({ dataUrl, mimeType }) {
  const apiKey = apiKeyInput.value.trim();
  if (!apiKey) {
    throw new Error('請先在左上角填入 Gemini API Key 才能轉換成標準正臉底圖。');
  }
  const res = await fetch('/api/frontalize-anchor', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      apiKey,
      model: modelSelect.value,
      imageBase64: dataUrl,
      mimeType,
      targetSize: '2K',
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `正臉底圖轉換失敗 (${res.status})`);
  }
  const outUrl = `data:${data.mimeType};base64,${data.imageBase64}`;
  const dims = await getImageDimensions(outUrl);
  return { dataUrl: outUrl, mimeType: data.mimeType, width: dims.width, height: dims.height };
}

// Test API Key Button
testApiBtn.addEventListener('click', async () => {
  apiStatusText.className = 'status-note';
  apiStatusText.textContent = '⏳ 正在測試 Paid API Key 並生成一張測試縮圖...';
  testApiBtn.disabled = true;
  try {
    const out = await callGenerateImage({
      prompt: 'A realistic studio photo of a ripe red apple on warm oak wood, soft daylight',
      useAnchor: false,
    });
    apiStatusText.className = 'status-note ok';
    apiStatusText.textContent = '✅ 金鑰驗證成功！模型已可正常生成圖片。';
    openLightbox(out.dataUrl, 'API 連線測試成功', `模型：${modelSelect.value} · 解析度：${sizeSelect.value}`);
  } catch (err) {
    apiStatusText.className = 'status-note err';
    apiStatusText.textContent = `❌ ${err.message}`;
  } finally {
    testApiBtn.disabled = false;
  }
});

// Generate Anchor Face
async function generateAnchorFace() {
  const desc = characterPromptInput.value.trim();
  if (!desc) {
    showToast('請先在「人物外觀設定」輸入角色外貌描述。');
    return;
  }
  genAnchorBtn.disabled = true;
  genAnchorBtn.textContent = '⏳ 正在生成基準定妝臉...';
  try {
    const anchorPrompt =
      `Photorealistic candid close-up portrait of ${desc}. ` +
      'Front-facing, clear unobstructed face, natural daylight, neutral soft background, ' +
      'shot on 85mm camera, authentic skin pores and natural lighting, no studio airbrushing, single person only.';
    const out = await callGenerateImage({ prompt: anchorPrompt, useAnchor: false });
    await setAnchor(out.dataUrl, out.mimeType);
    showToast('基準定妝臉已生成！確認滿意後即可點擊「一鍵批次生成全部鏡頭」。', 'success');
  } catch (err) {
    showToast(`生成基準臉失敗：${err.message}`, 'error');
  } finally {
    genAnchorBtn.disabled = false;
    genAnchorBtn.textContent = '✨ 重新生成基準定妝臉';
  }
}

genAnchorBtn.addEventListener('click', generateAnchorFace);

// Generate Single Shot
async function generateShot(shotId) {
  const shot = state.shots.find((s) => s.id === shotId);
  if (!shot) return;

  if (!state.anchor) {
    showToast('請先上傳或生成「基準定妝臉」，才能確保 16 張組圖鎖定同一張臉！', 'error');
    return;
  }

  shot.status = 'loading';
  shot.error = '';
  renderGrid();

  const fullPrompt =
    'Generate a new candid real-world photograph of the EXACT same person shown in the reference image. ' +
    'Keep the exact facial identity, bone structure, eyes, nose, lips, and age consistent, ' +
    `while changing the scene to: ${shot.prompt}. ` +
    'Natural realistic skin texture, authentic photography, no artificial smoothness, single person only.';

  try {
    const out = await callGenerateImage({ prompt: fullPrompt, useAnchor: true });
    const dims = await getImageDimensions(out.dataUrl);
    shot.dataUrl = out.dataUrl;
    shot.mimeType = out.mimeType;
    shot.width = dims.width;
    shot.height = dims.height;
    shot.status = 'done';
    shot.approved = true;
  } catch (err) {
    shot.status = 'error';
    shot.error = err.message;
  }
  renderGrid();
  updateMetrics();
  scheduleAutosave(true);
}

// Batch Generate All Enabled Shots
runBatchBtn.addEventListener('click', async () => {
  if (state.batchRunning) return;
  if (!apiKeyInput.value.trim()) {
    showToast('請先在左上角填入 Gemini API Key。');
    apiKeyInput.focus();
    return;
  }

  if (!state.anchor) {
    showToast('尚未建立基準定妝臉，正在為你先生成第 1 張基準臉...', 'success');
    await generateAnchorFace();
    if (!state.anchor) return;
  }

  const queue = state.shots.filter((s) => s.enabled && !s.dataUrl);
  const targets = queue.length > 0 ? queue : state.shots.filter((s) => s.enabled);

  if (targets.length === 0) {
    showToast('沒有已啟用的鏡頭可供生成。');
    return;
  }

  state.batchRunning = true;
  state.cancelBatch = false;
  runBatchBtn.classList.add('hidden');
  stopBatchBtn.classList.remove('hidden');
  batchProgressWrap.classList.remove('hidden');
  updateMetrics();

  let completed = 0;
  for (const shot of targets) {
    if (state.cancelBatch) break;
    batchProgressText.textContent = `正在生成：${shot.title}...`;
    batchProgressCount.textContent = `${completed} / ${targets.length}`;
    batchProgressBar.style.width = `${Math.round((completed / targets.length) * 100)}%`;

    await generateShot(shot.id);
    completed += 1;

    batchProgressCount.textContent = `${completed} / ${targets.length}`;
    batchProgressBar.style.width = `${Math.round((completed / targets.length) * 100)}%`;

    if (!state.cancelBatch && completed < targets.length) {
      await new Promise((r) => setTimeout(r, 900));
    }
  }

  state.batchRunning = false;
  runBatchBtn.classList.remove('hidden');
  stopBatchBtn.classList.add('hidden');
  renderGrid();
  updateMetrics();

  if (state.cancelBatch) {
    batchProgressText.textContent = `已手動中止，已完成 ${completed} / ${targets.length} 張（進度已自動存檔，下次開啟可直接接續）。`;
  } else {
    batchProgressText.textContent = `🎉 批次生成完成！請挑選滿意的照片，點右上角「匯出訓練包 (ZIP)」。`;
    showToast('組圖批次生成完成！你可以單張重抽不滿意的鏡頭，或直接匯出訓練包。', 'success');
  }
});

stopBatchBtn.addEventListener('click', () => {
  state.cancelBatch = true;
  stopBatchBtn.disabled = true;
  batchProgressText.textContent = '正在等待當前這張完成後停止...';
  setTimeout(() => { stopBatchBtn.disabled = false; }, 1500);
});

// Add Custom Shot
addShotBtn.addEventListener('click', () => {
  const num = state.shots.length + 1;
  state.shots.push({
    id: `custom_${Date.now()}`,
    title: `自訂鏡頭 #${num}`,
    category: 'closeup',
    enabled: true,
    prompt: 'half-body candid portrait wearing casual outfit in warm afternoon sunlight, natural smile, 50mm lens photo',
    status: 'idle',
    dataUrl: null,
    mimeType: 'image/png',
    width: 0,
    height: 0,
    approved: false,
    error: '',
  });
  renderGrid();
  updateMetrics();
  scheduleAutosave(true);
});

// Upload Extra Local Photos directly into Dataset
addExtraPhotosBtn.addEventListener('click', () => extraPhotosInput.click());
extraPhotosInput.addEventListener('change', async () => {
  const files = Array.from(extraPhotosInput.files || []);
  let lowResCount = 0;
  for (const f of files) {
    if (!f.type.startsWith('image/')) continue;
    const res = await readImageFile(f);
    const dims = await getImageDimensions(res.dataUrl);
    if (dims.width && dims.height && Math.min(dims.width, dims.height) < 768) {
      lowResCount += 1;
    }
    state.shots.unshift({
      id: `upload_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      title: f.name.replace(/\.[^.]+$/, ''),
      category: 'uploaded',
      enabled: true,
      prompt: '（從本機匯入的真實照片）',
      status: 'done',
      dataUrl: res.dataUrl,
      mimeType: res.mimeType,
      width: dims.width,
      height: dims.height,
      approved: true,
      error: '',
    });
  }
  extraPhotosInput.value = '';
  renderGrid();
  updateMetrics();
  if (files.length > 0) {
    scheduleAutosave(true);
    const lowTip = lowResCount > 0 ? `（其中 ${lowResCount} 張解析度偏小，可點卡片上「🔍 2K 修復」或交給 Colab 免費自動放大）` : '';
    showToast(`已匯入 ${files.length} 張本機照片並自動標記為核准！${lowTip}`, 'success');
  }
});

// Filter Tabs
document.querySelectorAll('.tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    state.filter = btn.dataset.filter;
    renderGrid();
  });
});

// Export ZIP Training Pack
exportPackBtn.addEventListener('click', async () => {
  const approved = getApprovedImages();
  if (approved.length === 0) return;

  exportPackBtn.disabled = true;
  const origLabel = exportPackBtn.innerHTML;
  exportPackBtn.innerHTML = '<span>⏳ 正在打包訓練包...</span>';

  try {
    const res = await fetch('/api/export-pack', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        projectName: projectNameInput.value.trim(),
        triggerWord: triggerWordInput.value.trim(),
        subject: subjectSelect.value,
        trainSteps: parseInt(stepsInput.value, 10) || 1500,
        loraRank: parseInt(rankSelect.value, 10) || 32,
        images: approved,
      }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || '封裝失敗');
    }

    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const safeName = (projectNameInput.value.trim() || 'krea2_portrait').replace(/[^a-zA-Z0-9_-]/g, '_');
    a.href = url;
    a.download = `${safeName}_training_pack.zip`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);

    showToast(`✅ 已匯出 ${approved.length} 張照片 ＋ 預填好參數的 Colab 腳本與 ComfyUI 工作流！`, 'success');
  } catch (err) {
    showToast(`匯出失敗：${err.message}`, 'error');
  } finally {
    exportPackBtn.innerHTML = origLabel;
    updateMetrics();
  }
});

// Lightbox & Before/After Compare Modal
function openLightbox(src, title, prompt) {
  modalImg.src = src;
  modalTitle.textContent = title;
  modalPrompt.textContent = prompt || '';
  lightboxModal.classList.remove('hidden');
}

function closeLightbox() {
  lightboxModal.classList.add('hidden');
  modalImg.src = '';
}

closeModalBtn.addEventListener('click', closeLightbox);
lightboxModal.querySelector('.modal-backdrop').addEventListener('click', closeLightbox);

function closeCompareModal() {
  compareModal.classList.add('hidden');
  state.compareTarget = null;
}

async function runCompareEnhancement() {
  const t = state.compareTarget;
  if (!t) return;

  const isFrontalize = t.mode === 'frontalize';
  compareAfterImg.classList.add('hidden');
  compareSpinner.classList.remove('hidden');
  compareSpinnerText.textContent = isFrontalize
    ? '正在轉換為正面平視、乾淨柔光的 2K 標準底圖...'
    : '正在執行高保真 2K 細節還原...';
  compareAfterDim.textContent = isFrontalize ? '轉換中...' : '修復中...';
  compareApplyBtn.disabled = true;
  compareRetryBtn.disabled = true;

  try {
    const out = isFrontalize
      ? await callFrontalizeAnchor({ dataUrl: t.origDataUrl, mimeType: t.origMime })
      : await callEnhanceImage({
          dataUrl: t.origDataUrl,
          mimeType: t.origMime,
          width: t.origW,
          height: t.origH,
        });
    if (!state.compareTarget) return;
    t.enhancedDataUrl = out.dataUrl;
    t.enhancedMime = out.mimeType;
    t.enhancedW = out.width;
    t.enhancedH = out.height;

    compareAfterImg.src = out.dataUrl;
    compareAfterDim.textContent = out.width && out.height ? `${out.width}×${out.height}` : '2K';
    compareSpinner.classList.add('hidden');
    compareAfterImg.classList.remove('hidden');
    compareApplyBtn.disabled = false;
  } catch (err) {
    compareSpinner.classList.add('hidden');
    compareAfterDim.textContent = '處理失敗';
    showToast(`${isFrontalize ? '正臉底圖轉換' : '2K 高清修復'}失敗：${err.message}`, 'error');
  } finally {
    compareRetryBtn.disabled = false;
  }
}

async function openEnhanceCompare({ kind, shotId = null, mode = 'enhance' }) {
  if (!apiKeyInput.value.trim()) {
    showToast('請先在左上角填入 Gemini API Key 才能執行圖片轉換或修復。');
    apiKeyInput.focus();
    return;
  }

  let origDataUrl = '';
  let origMime = 'image/jpeg';
  let origW = 0;
  let origH = 0;
  let title = '';
  const isFrontalize = mode === 'frontalize';

  if (kind === 'anchor') {
    if (!state.anchor) return;
    ({ dataUrl: origDataUrl, mimeType: origMime, width: origW, height: origH } = state.anchor);
    title = isFrontalize
      ? '🎯 轉換為標準正臉底圖（前後對比）'
      : '🔍 基準定妝臉 — 2K 高清修復前後對比';
  } else {
    const shot = state.shots.find((s) => s.id === shotId);
    if (!shot || !shot.dataUrl) return;
    ({ dataUrl: origDataUrl, mimeType: origMime, width: origW, height: origH } = shot);
    title = isFrontalize
      ? `🎯 ${shot.title} — 轉為標準正臉底圖`
      : `🔍 ${shot.title} — 2K 高清修復前後對比`;
  }

  state.compareTarget = {
    kind,
    shotId,
    mode,
    origDataUrl,
    origMime,
    origW,
    origH,
    enhancedDataUrl: null,
    enhancedMime: 'image/png',
    enhancedW: 0,
    enhancedH: 0,
  };

  compareTitle.textContent = title;
  compareSubtitle.textContent = isFrontalize
    ? '已將原圖重構為正面平視、乾淨柔光的 1:1 標準底圖。請確認右側五官是否仍像本人，若角度較偏可多按幾次「重新處理」。'
    : '請仔細確認右側修復後的五官、眼型與輪廓是否仍像本人，滿意再點擊套用。';
  compareAfterLabel.textContent = isFrontalize ? '標準正臉底圖 2K (After)' : '2K 高清修復 (After)';
  compareApplyBtn.textContent = isFrontalize ? '✓ 確認像本人・設為基準底圖' : '✓ 確認五官無誤・套用高清版';
  compareBeforeImg.src = origDataUrl;
  compareBeforeDim.textContent = origW && origH ? `${origW}×${origH}` : '原圖';
  compareModal.classList.remove('hidden');
  await runCompareEnhancement();
}

closeCompareBtn.addEventListener('click', closeCompareModal);
compareKeepOrigBtn.addEventListener('click', closeCompareModal);
compareModal.querySelector('.modal-backdrop').addEventListener('click', closeCompareModal);
compareRetryBtn.addEventListener('click', runCompareEnhancement);

compareApplyBtn.addEventListener('click', async () => {
  const t = state.compareTarget;
  if (!t || !t.enhancedDataUrl) return;

  if (t.kind === 'anchor' || t.mode === 'frontalize') {
    await setAnchor(t.enhancedDataUrl, t.enhancedMime);
    showToast(
      t.mode === 'frontalize'
        ? `✅ 已套用標準正臉底圖（${t.enhancedW}×${t.enhancedH}）！現在可以一鍵展開 16 張多視角組圖了。`
        : `✅ 已套用 2K 高清基準臉（${t.enhancedW}×${t.enhancedH}）！`,
      'success'
    );
  } else {
    const shot = state.shots.find((s) => s.id === t.shotId);
    if (shot) {
      shot.dataUrl = t.enhancedDataUrl;
      shot.mimeType = t.enhancedMime;
      shot.width = t.enhancedW;
      shot.height = t.enhancedH;
      shot.approved = true;
      renderGrid();
      updateMetrics();
      scheduleAutosave(true);
      showToast(`✅ 已套用 2K 高清修復版至「${shot.title}」！`, 'success');
    }
  }
  closeCompareModal();
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (!lightboxModal.classList.contains('hidden')) closeLightbox();
    if (!compareModal.classList.contains('hidden')) closeCompareModal();
  }
});

// Render Shots Grid
function renderGrid() {
  const visible = state.shots.filter((s) => {
    if (state.filter === 'all') return true;
    if (state.filter === 'approved') return s.approved && !!s.dataUrl;
    return s.category === state.filter;
  });

  shotsGrid.innerHTML = '';

  for (const shot of visible) {
    const card = document.createElement('article');
    card.className = `shot-card ${shot.approved && shot.dataUrl ? 'approved' : ''} ${!shot.enabled ? 'disabled-card' : ''}`;

    const media = document.createElement('div');
    media.className = 'shot-media';

    if (shot.status === 'loading') {
      media.innerHTML = `<div class="shot-placeholder"><div class="spinner"></div>正在繪製鏡頭...</div>`;
    } else if (shot.dataUrl) {
      const img = document.createElement('img');
      img.src = shot.dataUrl;
      img.alt = shot.title;
      img.addEventListener('click', () => openLightbox(shot.dataUrl, shot.title, shot.prompt));
      media.appendChild(img);

      const resInfo = formatResBadge(shot.width, shot.height);
      if (resInfo) {
        const resEl = document.createElement('span');
        resEl.className = `res-badge ${resInfo.cls}`;
        resEl.textContent = resInfo.text;
        media.appendChild(resEl);
      }
    } else {
      media.innerHTML = `<div class="shot-placeholder">尚未生成<br />點下方按鈕單獨生成或按批次生成</div>`;
    }

    const overlay = document.createElement('div');
    overlay.className = 'shot-overlay-top';
    const chip = document.createElement('span');
    chip.className = `chip ${shot.category}`;
    chip.textContent = CATEGORY_LABELS[shot.category] || shot.category;
    overlay.appendChild(chip);

    if (shot.dataUrl) {
      const approveBtn = document.createElement('button');
      approveBtn.type = 'button';
      approveBtn.className = `approve-badge ${shot.approved ? 'on' : ''}`;
      approveBtn.textContent = shot.approved ? '✓ 採用' : '未採用';
      approveBtn.addEventListener('click', () => {
        shot.approved = !shot.approved;
        renderGrid();
        updateMetrics();
        scheduleAutosave(true);
      });
      overlay.appendChild(approveBtn);
    }
    media.appendChild(overlay);
    card.appendChild(media);

    const body = document.createElement('div');
    body.className = 'shot-body';

    const titleRow = document.createElement('div');
    titleRow.className = 'shot-title-row';

    const titleEl = document.createElement('span');
    titleEl.className = 'shot-title';
    titleEl.textContent = shot.title;

    const enableLabel = document.createElement('label');
    enableLabel.className = 'checkbox-inline';
    const enableBox = document.createElement('input');
    enableBox.type = 'checkbox';
    enableBox.checked = shot.enabled;
    enableBox.addEventListener('change', () => {
      shot.enabled = enableBox.checked;
      renderGrid();
      updateMetrics();
      scheduleAutosave(true);
    });
    enableLabel.append(enableBox, document.createTextNode('啟用'));
    titleRow.append(titleEl, enableLabel);
    body.appendChild(titleRow);

    if (shot.category !== 'uploaded') {
      const promptArea = document.createElement('textarea');
      promptArea.className = 'shot-prompt';
      promptArea.value = shot.prompt;
      promptArea.rows = 3;
      promptArea.addEventListener('input', () => {
        shot.prompt = promptArea.value;
        scheduleAutosave(false);
      });
      body.appendChild(promptArea);
    }

    if (shot.error) {
      const errEl = document.createElement('p');
      errEl.className = 'shot-error';
      errEl.textContent = `錯誤：${shot.error}`;
      body.appendChild(errEl);
    }

    const footer = document.createElement('div');
    footer.className = 'shot-footer';

    if (shot.category !== 'uploaded') {
      const genBtn = document.createElement('button');
      genBtn.type = 'button';
      genBtn.className = 'btn btn-secondary btn-sm btn-full';
      genBtn.disabled = shot.status === 'loading' || state.batchRunning;
      genBtn.textContent = shot.dataUrl ? '↻ 重抽' : '▶ 生成這張';
      genBtn.addEventListener('click', () => generateShot(shot.id));
      footer.appendChild(genBtn);
    }

    if (shot.dataUrl) {
      const enhBtn = document.createElement('button');
      enhBtn.type = 'button';
      enhBtn.className = 'btn btn-accent btn-sm';
      enhBtn.disabled = shot.status === 'loading' || state.batchRunning;
      enhBtn.textContent = '🔍 2K 修復';
      enhBtn.title = '高保真修復並放大至 2K（可前後對比後再套用）';
      enhBtn.addEventListener('click', () => openEnhanceCompare({ kind: 'shot', shotId: shot.id }));
      footer.appendChild(enhBtn);

      if (shot.category === 'uploaded') {
        const frontBtn = document.createElement('button');
        frontBtn.type = 'button';
        frontBtn.className = 'btn btn-secondary btn-sm';
        frontBtn.disabled = shot.status === 'loading' || state.batchRunning;
        frontBtn.textContent = '🎯 轉底圖';
        frontBtn.title = '將這張照片轉換為標準正面 2K 基準底圖並設為定妝臉';
        frontBtn.addEventListener('click', () =>
          openEnhanceCompare({ kind: 'shot', shotId: shot.id, mode: 'frontalize' })
        );
        footer.appendChild(frontBtn);
      }
    }

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'btn btn-ghost btn-sm';
    delBtn.title = '移除此鏡頭';
    delBtn.textContent = '✕';
    delBtn.disabled = state.batchRunning;
    delBtn.addEventListener('click', () => {
      state.shots = state.shots.filter((s) => s.id !== shot.id);
      renderGrid();
      updateMetrics();
      scheduleAutosave(true);
    });
    footer.appendChild(delBtn);

    body.appendChild(footer);
    card.appendChild(body);
    shotsGrid.appendChild(card);
  }
}

// =========================================================================
// Local Browser Auto-Save (IndexedDB) + Project Snapshot (.persona.json)
// =========================================================================
const IDB_NAME = 'persona_studio_workspace_v1';
const IDB_STORE = 'snapshots';
const IDB_KEY = 'active_workspace';

let autosaveTimer = null;

function formatClockTime(isoOrDate) {
  const d = isoOrDate ? new Date(isoOrDate) : new Date();
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleTimeString('zh-TW', { hour12: false, hour: '2-digit', minute: '2-digit' });
}

function setAutosaveUI(mode, text) {
  if (!autosaveBadge || !autosaveText) return;
  autosaveBadge.classList.remove('saved', 'saving', 'warn');
  if (mode) autosaveBadge.classList.add(mode);
  autosaveText.textContent = text;
}

function openWorkspaceDB() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('此瀏覽器不支援 IndexedDB'));
      return;
    }
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error('開啟本機資料庫失敗'));
  });
}

async function writeSnapshotToDB(snapshot) {
  const db = await openWorkspaceDB();
  try {
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).put(snapshot, IDB_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error('寫入本機存檔失敗'));
      tx.onabort = () => reject(tx.error || new Error('寫入本機存檔被中止'));
    });
  } finally {
    db.close();
  }
}

async function readSnapshotFromDB() {
  const db = await openWorkspaceDB();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(IDB_KEY);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error || new Error('讀取本機存檔失敗'));
    });
  } finally {
    db.close();
  }
}

async function clearSnapshotInDB() {
  const db = await openWorkspaceDB();
  try {
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).delete(IDB_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error('清除本機存檔失敗'));
    });
  } finally {
    db.close();
  }
}

function buildWorkspaceSnapshot() {
  return {
    version: 1,
    savedAt: new Date().toISOString(),
    settings: {
      model: modelSelect.value,
      size: sizeSelect.value,
      ratio: ratioSelect.value,
      includeAnchor: includeAnchorCheck.checked,
      characterPrompt: characterPromptInput.value,
      projectName: projectNameInput.value,
      triggerWord: triggerWordInput.value,
      subject: subjectSelect.value,
      steps: stepsInput.value,
      rank: rankSelect.value,
    },
    anchor: state.anchor
      ? {
          dataUrl: state.anchor.dataUrl,
          mimeType: state.anchor.mimeType,
          width: state.anchor.width,
          height: state.anchor.height,
        }
      : null,
    shots: state.shots.map((s) => ({
      id: s.id,
      title: s.title,
      category: s.category,
      enabled: !!s.enabled,
      prompt: s.prompt || '',
      status: s.dataUrl ? 'done' : s.status === 'error' ? 'error' : 'idle',
      dataUrl: s.dataUrl || null,
      mimeType: s.mimeType || 'image/png',
      width: s.width || 0,
      height: s.height || 0,
      approved: !!s.approved,
      error: s.error || '',
    })),
  };
}

async function applyWorkspaceSnapshot(snap, { persist = false } = {}) {
  if (!snap || typeof snap !== 'object') return { restoredAnchor: false, restoredPhotos: 0 };

  state.isHydrating = true;
  try {
    const s = snap.settings || {};
    if (s.model && [...modelSelect.options].some((o) => o.value === s.model)) modelSelect.value = s.model;
    if (s.size && [...sizeSelect.options].some((o) => o.value === s.size)) sizeSelect.value = s.size;
    if (s.ratio && [...ratioSelect.options].some((o) => o.value === s.ratio)) ratioSelect.value = s.ratio;
    if (typeof s.includeAnchor === 'boolean') includeAnchorCheck.checked = s.includeAnchor;
    if (typeof s.characterPrompt === 'string') characterPromptInput.value = s.characterPrompt;
    if (typeof s.projectName === 'string') projectNameInput.value = s.projectName;
    if (typeof s.triggerWord === 'string') triggerWordInput.value = s.triggerWord;
    if (s.subject && [...subjectSelect.options].some((o) => o.value === s.subject)) subjectSelect.value = s.subject;
    if (s.steps !== undefined && s.steps !== null) stepsInput.value = String(s.steps);
    if (s.rank && [...rankSelect.options].some((o) => o.value === String(s.rank))) rankSelect.value = String(s.rank);

    if (Array.isArray(snap.shots) && snap.shots.length > 0) {
      state.shots = snap.shots.map((item, idx) => ({
        id: String(item.id || `shot_restored_${idx}`),
        title: String(item.title || `鏡頭 #${idx + 1}`),
        category: CATEGORY_LABELS[item.category] ? item.category : 'closeup',
        enabled: item.enabled !== false,
        prompt: String(item.prompt || ''),
        status: item.dataUrl ? 'done' : 'idle',
        dataUrl: typeof item.dataUrl === 'string' ? item.dataUrl : null,
        mimeType: item.mimeType || 'image/png',
        width: Number(item.width) || 0,
        height: Number(item.height) || 0,
        approved: !!item.approved && !!item.dataUrl,
        error: '',
      }));
    } else {
      state.shots = createDefaultShots();
    }

    if (snap.anchor && typeof snap.anchor.dataUrl === 'string') {
      await setAnchor(snap.anchor.dataUrl, snap.anchor.mimeType || 'image/jpeg', { skipSave: true });
    } else {
      clearAnchor({ skipSave: true });
    }

    renderGrid();
    updateMetrics();

    const restoredPhotos = state.shots.filter((sh) => !!sh.dataUrl).length;
    return { restoredAnchor: !!state.anchor, restoredPhotos };
  } finally {
    state.isHydrating = false;
    if (persist) {
      scheduleAutosave(true);
    }
  }
}

async function flushAutosaveNow() {
  if (state.isHydrating) return;
  clearTimeout(autosaveTimer);
  autosaveTimer = null;
  setAutosaveUI('saving', '儲存進度中...');
  try {
    const snap = buildWorkspaceSnapshot();
    await writeSnapshotToDB(snap);
    setAutosaveUI('saved', `已自動存檔 ${formatClockTime(snap.savedAt)}`);
  } catch (err) {
    console.warn('IndexedDB autosave failed:', err);
    setAutosaveUI('warn', '無法自動存檔（建議手動備份）');
  }
}

function scheduleAutosave(immediate = false) {
  if (state.isHydrating) return;
  clearTimeout(autosaveTimer);
  if (immediate) {
    flushAutosaveNow();
  } else {
    setAutosaveUI('saving', '待儲存...');
    autosaveTimer = setTimeout(() => {
      flushAutosaveNow();
    }, 350);
  }
}

document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'hidden' && autosaveTimer) {
    flushAutosaveNow();
  }
});

// Export Project Snapshot (.persona.json)
saveProjectFileBtn.addEventListener('click', () => {
  const snap = buildWorkspaceSnapshot();
  const safeName = (projectNameInput.value.trim() || 'persona_studio').replace(/[^a-zA-Z0-9_-]/g, '_');
  const blob = new Blob([JSON.stringify(snap)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${safeName}.persona.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  showToast('💾 已下載專案進度檔（含基準臉與已生成原圖，不含 API Key）。', 'success');
});

// Load Project Snapshot (.persona.json)
loadProjectFileBtn.addEventListener('click', () => {
  if (state.batchRunning) return;
  loadProjectFileInput.click();
});

loadProjectFileInput.addEventListener('change', async () => {
  const file = loadProjectFileInput.files?.[0];
  loadProjectFileInput.value = '';
  if (!file) return;
  try {
    const text = await file.text();
    const snap = JSON.parse(text);
    if (!snap || typeof snap !== 'object' || (!Array.isArray(snap.shots) && !snap.anchor && !snap.settings)) {
      throw new Error('這不是有效的 Persona Studio 進度檔。');
    }
    const { restoredAnchor, restoredPhotos } = await applyWorkspaceSnapshot(snap, { persist: true });
    showToast(
      `📂 已還原進度檔（${restoredAnchor ? '含基準臉 · ' : ''}已載入 ${restoredPhotos} 張照片），可直接繼續生成！`,
      'success'
    );
  } catch (err) {
    showToast(`載入進度檔失敗：${err.message}`, 'error');
  }
});

// Reset Workspace for a New Character
resetWorkspaceBtn.addEventListener('click', async () => {
  if (state.batchRunning) return;
  const hasProgress = !!state.anchor || state.shots.some((s) => !!s.dataUrl);
  if (hasProgress) {
    const ok = window.confirm('確定要清空目前的基準臉、已生成照片與本機自動存檔，開始製作新角色嗎？（不會清除 API Key）');
    if (!ok) return;
  }

  state.isHydrating = true;
  try {
    clearAnchor({ skipSave: true });
    state.shots = createDefaultShots();
    state.filter = 'all';
    document.querySelectorAll('.tab').forEach((b) => {
      b.classList.toggle('active', b.dataset.filter === 'all');
    });
    characterPromptInput.value = DEFAULT_CHARACTER_PROMPT;
    projectNameInput.value = 'my_krea2_portrait_v1';
    triggerWordInput.value = 'k2char';
    subjectSelect.value = 'woman';
    stepsInput.value = '1500';
    rankSelect.value = '32';
    includeAnchorCheck.checked = true;
    batchProgressWrap.classList.add('hidden');

    await clearSnapshotInDB().catch(() => {});
    renderGrid();
    updateMetrics();
    setAutosaveUI('', '已清空・準備新角色');
    showToast('🗑️ 已清空舊進度，可以開始製作新角色！', 'success');
  } finally {
    state.isHydrating = false;
  }
});

// Initial Render + Restore Last Session from IndexedDB
renderGrid();
updateMetrics();

(async function hydrateWorkspaceOnStartup() {
  try {
    const snap = await readSnapshotFromDB();
    if (!snap) {
      setAutosaveUI('saved', '自動存檔已啟用');
      return;
    }
    const { restoredAnchor, restoredPhotos } = await applyWorkspaceSnapshot(snap, { persist: false });
    const timeLabel = formatClockTime(snap.savedAt);
    setAutosaveUI('saved', timeLabel ? `已自動存檔 ${timeLabel}` : '已還原上次進度');
    if (restoredAnchor || restoredPhotos > 0) {
      const pending = state.shots.filter((s) => s.enabled && !s.dataUrl).length;
      const resumeHint = pending > 0 ? `貼上金鑰即可繼續生成剩餘 ${pending} 張！` : '可以直接挑選或匯出訓練包！';
      showToast(
        `💾 已自動還原上次進度（${restoredAnchor ? '基準臉 ＋ ' : ''}已生成 ${restoredPhotos} 張照片），${resumeHint}`,
        'success'
      );
    }
  } catch (err) {
    console.warn('IndexedDB restore unavailable:', err);
    setAutosaveUI('warn', '無痕模式不支援自動存檔');
  }
})();

