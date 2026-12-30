"""Unit tests for GPU VRAM auto-tiering (L4 / A100 40G / A100 80G / H100)."""

from __future__ import annotations

import unittest

from comfy_modular import detect_gpu_tier, resolve_video_quality


class TestGPUProfile(unittest.TestCase):
    def test_detect_gpu_tiers(self) -> None:
        l4 = detect_gpu_tier(22.5, "NVIDIA L4")
        self.assertEqual(l4["tier"], "standard_24g")
        self.assertEqual(l4["comfy_vram_flags"], [])
        self.assertEqual(l4["default_h3_profile"], "prism_lite")
        self.assertEqual(l4["default_video_mp"], 0.4)
        self.assertTrue(l4["free_between_stages"])

        a100_40 = detect_gpu_tier(40.0, "NVIDIA A100-SXM4-40GB")
        self.assertEqual(a100_40["tier"], "mid_40g")
        self.assertEqual(a100_40["default_h3_profile"], "toybox_selflift")
        self.assertEqual(a100_40["default_video_mp"], 0.9)
        self.assertTrue(a100_40["default_fast_mode"])
        self.assertTrue(a100_40["free_between_stages"])

        h100 = detect_gpu_tier(80.0, "NVIDIA H100 80GB HBM3")
        self.assertEqual(h100["tier"], "high_80g")
        self.assertEqual(h100["comfy_vram_flags"], ["--highvram"])
        self.assertEqual(h100["default_h3_profile"], "toybox_selflift")
        self.assertEqual(h100["default_video_mp"], 1.5)
        self.assertFalse(h100["default_fast_mode"])
        self.assertFalse(h100["free_between_stages"])

    def test_resolve_video_quality_auto_and_overrides(self) -> None:
        self.assertEqual(resolve_video_quality(24.0, video_quality="auto", fast_mode_setting="auto"), (0.4, True))
        self.assertEqual(resolve_video_quality(40.0, video_quality="auto", fast_mode_setting="auto"), (0.9, True))
        self.assertEqual(resolve_video_quality(80.0, video_quality="auto", fast_mode_setting="auto"), (1.5, False))

        # Manual overrides
        self.assertEqual(resolve_video_quality(24.0, video_quality="720p (0.9MP)", fast_mode_setting="normal"), (0.9, False))
        self.assertEqual(resolve_video_quality(80.0, video_quality="custom", custom_mp=1.2, fast_mode_setting="fast"), (1.2, True))


if __name__ == "__main__":
    unittest.main()
