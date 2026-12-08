"""Unit tests for local CPU FP32 LoRA stream-merge and export utilities."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("safetensors") is not None


class TestLocalExportTools(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "torch and safetensors required")
    def test_stream_merge_fp32_exact_math(self) -> None:
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        from scripts.export_local_compact_v2 import stream_merge_adapter_into_hf_safetensors

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_dir = tmp_path / "base"
            adapter_dir = tmp_path / "adapter"
            merged_dir = tmp_path / "merged"
            base_dir.mkdir()
            adapter_dir.mkdir()

            w0 = torch.randn((8, 6), dtype=torch.bfloat16)
            w_untouched = torch.randn((4, 4), dtype=torch.bfloat16)
            save_file(
                {
                    "model.language_model.layers.0.self_attn.q_proj.weight": w0,
                    "model.visual.patch_embed.weight": w_untouched,
                },
                str(base_dir / "model.safetensors"),
            )
            (base_dir / "config.json").write_text('{"architectures": ["Qwen3_5ForConditionalGeneration"]}\n')

            r, alpha = 4, 8
            a_t = torch.randn((r, 6), dtype=torch.float32) * 0.1
            b_t = torch.randn((8, r), dtype=torch.float32) * 0.1
            save_file(
                {
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a_t,
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b_t,
                },
                str(adapter_dir / "adapter_model.safetensors"),
            )
            (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha}) + "\n")

            stats = stream_merge_adapter_into_hf_safetensors(
                base_dir,
                adapter_dir,
                merged_dir,
                max_shard_bytes=1024 * 1024,
                out_dtype="float16",
            )
            self.assertEqual(stats["merged_layers"], 1)
            self.assertEqual(stats["nonzero_layers"], 1)
            self.assertGreater(stats["mean_delta_l2"], 0.0)
            self.assertTrue((merged_dir / "config.json").is_file())

            index = json.loads((merged_dir / "model.safetensors.index.json").read_text())
            shard_path = merged_dir / index["weight_map"]["model.language_model.layers.0.self_attn.q_proj.weight"]

            expected = (w0.float() + (b_t @ a_t) * (alpha / r)).to(torch.float16)
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                got = f.get_tensor("model.language_model.layers.0.self_attn.q_proj.weight")
                got_vis = f.get_tensor("model.visual.patch_embed.weight")

            self.assertEqual(got.dtype, torch.float16)
            self.assertTrue(torch.allclose(got, expected, atol=1e-4, rtol=1e-3))
            self.assertTrue(torch.equal(got_vis, w_untouched.to(torch.float16)))

    def test_cpu_moe_runtime_config_and_oc_open_v3(self) -> None:
        from openchoice.llamacpp import (
            _ABORT,
            CPU_MOE_MODES,
            CPU_MOE_PATTERNS,
            RuntimeConfig,
            _library,
            estimate_gpu_vram_mib,
        )

        self.assertEqual(CPU_MOE_MODES, ("off", "exps", "vram4g"))
        for mode in CPU_MOE_MODES:
            cfg = RuntimeConfig(cpu_moe=mode)
            self.assertEqual(cfg.cpu_moe, mode)
        with self.assertRaises(ValueError):
            RuntimeConfig(cpu_moe="bogus")

        self.assertIn("exps", CPU_MOE_PATTERNS["vram4g"])
        self.assertIn("per_layer_token_embd", CPU_MOE_PATTERNS["vram4g"])
        self.assertIn("token_embd", CPU_MOE_PATTERNS["vram4g"])

        so_path = Path(__file__).resolve().parents[1] / ".runtime/llamacpp-bridge-cpu.so"
        if so_path.is_file():
            lib = _library(so_path)
            self.assertTrue(hasattr(lib, "oc_open_v3"))
            handle = lib.oc_open_v3(
                b"/nonexistent.gguf", b"", 1, 0, 512, 128, 1, 0, b"[invalid_regex", _ABORT(0), None
            )
            self.assertFalse(handle)

        q4_shard1 = (
            Path(__file__).resolve().parents[1]
            / "models/qwen4-35b-a3b-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
        )
        if q4_shard1.is_file():
            vram_mib = estimate_gpu_vram_mib(q4_shard1, cpu_moe="vram4g", n_ctx=8192, kv_q8=True)
            self.assertLess(vram_mib, 4096)

    def test_full_attention_only_lora_targets_and_auto_nc(self) -> None:
        from decision_training.backbones import resolve_lora_target_modules
        from openchoice.llamacpp import MASK_MODES

        self.assertIn("auto_nc", MASK_MODES)
        fake_names = [
            "model.layers.0.linear_attn.in_proj_qkv",
            "model.layers.0.mlp.gate_proj",
            "model.layers.3.self_attn.q_proj",
            "model.layers.3.self_attn.o_proj",
            "model.layers.3.mlp.gate_proj",
            "model.layers.7.self_attn.k_proj",
            "model.layers.7.mlp.down_proj",
        ]
        all_t = resolve_lora_target_modules(fake_names, "baselabs/elephant-1", full_attention_only=False)
        fa_t = resolve_lora_target_modules(
            fake_names, "baselabs/elephant-1", full_attention_only=True, full_attention_layers=[3, 7]
        )
        self.assertEqual(len(all_t), 7)
        self.assertEqual(len(fa_t), 5)
        self.assertTrue(all(".layers.0." not in n for n in fa_t))


if __name__ == "__main__":
    unittest.main()
