const express = require('express');
const {
  ApiError,
  generatePortrait,
  enhancePortrait2K,
  frontalizeAnchorPortrait,
} = require('../services/gemini');

const router = express.Router();

function handleError(res, label, err) {
  if (err instanceof ApiError) {
    return res.status(err.status).json({ error: err.message, ...err.extra });
  }
  console.error(`${label}:`, err.message);
  return res.status(500).json({ error: `${label}：${err.message}` });
}

// Stateless proxy to Gemini API for multi-angle character portrait generation
router.post('/generate-image', async (req, res) => {
  try {
    const result = await generatePortrait(req.body || {});
    return res.json(result);
  } catch (err) {
    return handleError(res, '伺服器呼叫異常', err);
  }
});

// Strict identity-preserving 2K photo restoration & super-resolution
router.post('/enhance-image', async (req, res) => {
  try {
    const result = await enhancePortrait2K(req.body || {});
    return res.json(result);
  } catch (err) {
    return handleError(res, '高清修復請求異常', err);
  }
});

// Convert any non-frontal, distant, or cluttered photo into a canonical front-facing 2K base anchor portrait
router.post('/frontalize-anchor', async (req, res) => {
  try {
    const result = await frontalizeAnchorPortrait(req.body || {});
    return res.json(result);
  } catch (err) {
    return handleError(res, '正臉底圖轉換異常', err);
  }
});

module.exports = router;
