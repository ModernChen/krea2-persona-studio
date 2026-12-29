const ALLOWED_MODELS = new Set([
  'gemini-nano-banana-3',
  'gemini-nano-banana-2.1',
  'gemini-3-pro-image',
  'gemini-3.1-flash-image',
]);

class ApiError extends Error {
  constructor(status, message, extra = {}) {
    super(message);
    this.status = status;
    this.extra = extra;
  }
}

function stripDataUrlPrefix(raw) {
  if (!raw || typeof raw !== 'string') return '';
  return raw.includes(',') ? raw.split(',').pop() : raw;
}

function validateApiKeyAndModel(apiKey, model) {
  if (!apiKey || typeof apiKey !== 'string' || !apiKey.trim()) {
    throw new ApiError(400, '請先填入有效的 Gemini API Key。');
  }
  if (!ALLOWED_MODELS.has(model)) {
    throw new ApiError(400, `不支援的模型名稱：${model}`);
  }
}

async function callGeminiImageEndpoint({ apiKey, model, parts, aspectRatio = '1:1', imageSize = '1K', emptyFallbackHint = '' }) {
  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`;
  const upstream = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-goog-api-key': apiKey.trim(),
    },
    body: JSON.stringify({
      contents: [{ role: 'user', parts }],
      generationConfig: {
        responseModalities: ['IMAGE'],
        imageConfig: {
          aspectRatio: aspectRatio || '1:1',
          imageSize: imageSize || '1K',
        },
      },
    }),
  });

  const data = await upstream.json().catch(() => ({}));

  if (!upstream.ok) {
    const rawMsg = data?.error?.message || `上游 API 錯誤 (${upstream.status})`;
    let hint = '';
    if (upstream.status === 403 || /billing|free tier|permission/i.test(rawMsg)) {
      hint = '（請確認這把 API Key 屬於已開通 Paid Tier 且預付餘額 > $0 的專案）';
    } else if (upstream.status === 429) {
      hint = '（請求過於頻繁，請稍候幾秒再試）';
    } else if (upstream.status === 404) {
      hint = '（找不到此模型，請嘗試切換模型選單中的其他版本）';
    }
    throw new ApiError(upstream.status, `${rawMsg}${hint}`);
  }

  const candidates = data?.candidates || [];
  let imageBase64 = null;
  let mimeType = 'image/png';
  let textNote = '';

  for (const cand of candidates) {
    for (const p of cand?.content?.parts || []) {
      const inline = p.inlineData || p.inline_data;
      if (inline && inline.data && !imageBase64) {
        imageBase64 = inline.data;
        mimeType = inline.mimeType || inline.mime_type || 'image/png';
      }
      if (p.text) {
        textNote += p.text + '\n';
      }
    }
  }

  if (!imageBase64) {
    const finishReason = candidates[0]?.finishReason || data?.promptFeedback?.blockReason || 'UNKNOWN';
    const msg = emptyFallbackHint
      ? `${emptyFallbackHint}（原因：${finishReason}）`
      : `模型未回傳圖片（原因：${finishReason}）。請調整描述詞避開敏感字眼後再試。`;
    throw new ApiError(422, msg, { textNote: textNote.trim() });
  }

  return { imageBase64, mimeType, textNote: textNote.trim() };
}

async function generatePortrait({
  apiKey,
  model = 'gemini-nano-banana-3',
  prompt,
  anchorBase64,
  anchorMimeType = 'image/jpeg',
  aspectRatio = '1:1',
  imageSize = '1K',
}) {
  validateApiKeyAndModel(apiKey, model);
  if (!prompt || typeof prompt !== 'string' || !prompt.trim()) {
    throw new ApiError(400, '請提供生成提示詞。');
  }

  const parts = [];
  if (anchorBase64 && typeof anchorBase64 === 'string') {
    parts.push({
      inlineData: {
        mimeType: anchorMimeType || 'image/jpeg',
        data: stripDataUrlPrefix(anchorBase64),
      },
    });
  }
  parts.push({ text: prompt.trim() });

  return callGeminiImageEndpoint({ apiKey, model, parts, aspectRatio, imageSize });
}

async function enhancePortrait2K({
  apiKey,
  model = 'gemini-nano-banana-3',
  imageBase64,
  mimeType = 'image/jpeg',
  aspectRatio = '1:1',
  targetSize = '2K',
}) {
  validateApiKeyAndModel(apiKey, model);
  if (!imageBase64 || typeof imageBase64 !== 'string') {
    throw new ApiError(400, '缺少要修復的原始圖片。');
  }

  const restorePrompt =
    'High-fidelity photographic restoration and super-resolution upscale of this exact input photograph. ' +
    "Strictly preserve the subject's exact facial identity, bone structure, eye/nose/lips geometry, age, expression, hairstyle, clothing, pose, lighting direction, and background composition without altering who the person is. " +
    'Remove JPEG compression artifacts, pixelation, noise, and mild lens blur; recover natural crisp skin texture, pores, eyelashes, eye catchlights, and fine hair strands so it looks like a native sharp high-resolution camera photograph. ' +
    'CRITICAL: Do NOT beautify, smooth skin artificially, change facial features, or turn the person into a different face.';

  const parts = [
    { inlineData: { mimeType: mimeType || 'image/jpeg', data: stripDataUrlPrefix(imageBase64) } },
    { text: restorePrompt },
  ];

  const res = await callGeminiImageEndpoint({
    apiKey,
    model,
    parts,
    aspectRatio,
    imageSize: targetSize === '1K' ? '1K' : '2K',
    emptyFallbackHint: '高清修復未回傳圖片，請稍後再試或改用 Colab 免費 Real-ESRGAN 放大',
  });
  return { imageBase64: res.imageBase64, mimeType: res.mimeType };
}

async function frontalizeAnchorPortrait({
  apiKey,
  model = 'gemini-nano-banana-3',
  imageBase64,
  mimeType = 'image/jpeg',
  targetSize = '2K',
}) {
  validateApiKeyAndModel(apiKey, model);
  if (!imageBase64 || typeof imageBase64 !== 'string') {
    throw new ApiError(400, '缺少要轉換的原始圖片。');
  }

  const frontalizePrompt =
    'Generate a clean, canonical front-facing base reference portrait of the EXACT same person shown in the input photo, ' +
    'designed specifically as a master identity reference image for consistent multi-angle character generation. ' +
    "CRITICAL IDENTITY LOCK: Strictly preserve the person's exact facial bone structure, eye shape and spacing, eyebrows, nose bridge and tip, lip shape, jawline, chin, ears, age, natural skin tone, moles/freckles, and hairstyle from the input photo. " +
    'CANONICAL FRAMING & LIGHTING: Re-orient the head and shoulders to a centered, straight-on eye-level front-facing close-up (head and upper shoulders only, face clearly visible and completely unobstructed by hands, sunglasses, hair covering eyes, or objects). ' +
    'Give a calm, relaxed neutral expression with mouth gently closed and eyes looking directly into the camera. ' +
    'Use clean, even, soft front natural daylight (remove any harsh colored cast, dark shadows, or busy background from the original photo) against a plain soft neutral light-gray studio backdrop, wearing a simple plain neutral crew-neck top. ' +
    'Shot on an 85mm portrait lens with authentic realistic skin pores and natural hair texture. Do NOT beautify, de-age, or turn them into a generic face.';

  const parts = [
    { inlineData: { mimeType: mimeType || 'image/jpeg', data: stripDataUrlPrefix(imageBase64) } },
    { text: frontalizePrompt },
  ];

  const res = await callGeminiImageEndpoint({
    apiKey,
    model,
    parts,
    aspectRatio: '1:1',
    imageSize: targetSize === '1K' ? '1K' : '2K',
    emptyFallbackHint: '正臉底圖轉換未回傳圖片，請換一張臉部較清楚的原圖或重試',
  });
  return { imageBase64: res.imageBase64, mimeType: res.mimeType };
}

module.exports = {
  ALLOWED_MODELS,
  ApiError,
  generatePortrait,
  enhancePortrait2K,
  frontalizeAnchorPortrait,
};
