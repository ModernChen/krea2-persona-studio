const express = require('express');
const { buildTrainingPackZip } = require('../services/packBuilder');

const router = express.Router();

// Package curated images + config.json + pipeline/ + thin Colab Runner + ComfyUI Workflow into a single ZIP
router.post('/export-pack', async (req, res) => {
  try {
    const { images = [], projectName, triggerWord, subject, trainSteps, loraRank } = req.body || {};

    if (!Array.isArray(images) || images.length === 0) {
      return res.status(400).json({ error: '目前沒有已核准的圖片可匯出，請先生成或上傳至少 1 張照片。' });
    }

    const { buffer, filename } = await buildTrainingPackZip({
      projectName,
      triggerWord,
      subject,
      trainSteps,
      loraRank,
      images,
    });

    res.setHeader('Content-Type', 'application/zip');
    res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
    return res.send(buffer);
  } catch (err) {
    console.error('Export pack error:', err.message);
    return res.status(500).json({ error: `封裝訓練包失敗：${err.message}` });
  }
});

module.exports = router;
