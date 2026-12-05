"""Local SLM manager. Offline by design: never downloads weights."""
from __future__ import annotations

import os
import time
from pathlib import Path

from ..core.config import settings

SUPPORTED = [
    {"name": "Qwen2.5-0.5B-Instruct", "params_b": 0.5, "dir": "Qwen2.5-0.5B-Instruct"},
    {"name": "Qwen2.5-1.5B-Instruct", "params_b": 1.5, "dir": "Qwen2.5-1.5B-Instruct"},
    {"name": "Llama-3.2-1B-Instruct", "params_b": 1.2, "dir": "Llama-3.2-1B-Instruct"},
    {"name": "SmolLM2-1.7B-Instruct", "params_b": 1.7, "dir": "SmolLM2-1.7B-Instruct"},
    {"name": "TinyLlama-1.1B-Chat", "params_b": 1.1, "dir": "TinyLlama-1.1B-Chat-v1.0"},
]


class LLMManager:
    def __init__(self):
        self.model = self.tok = None
        self.name: str | None = None
        self.loaded = False
        self.logs: list[str] = []
        self.quant = settings.QUANTIZATION
        self.last_tps: float | None = None

    def _log(self, m: str):
        self.logs.append(f"{time.strftime('%H:%M:%S')} {m}")
        self.logs = self.logs[-200:]

    def available(self) -> list[dict]:
        out = []
        for m in SUPPORTED:
            p = settings.MODEL_DIR / m["dir"]
            out.append({**m, "path": str(p), "installed": (p / "config.json").exists(),
                        "loaded": self.loaded and self.name == m["name"]})
        return out

    def load(self, name: str, quantization: str | None = None) -> dict:
        entry = next((m for m in SUPPORTED if m["name"] == name), None)
        if not entry:
            raise ValueError("Unknown model name")
        path = settings.MODEL_DIR / entry["dir"]
        if not (path / "config.json").exists():
            raise FileNotFoundError("Model not installed. Please configure a local model directory.")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        q = quantization or self.quant
        kw: dict = {"local_files_only": True}
        if torch.cuda.is_available():
            if q in ("4bit", "8bit"):
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=q == "4bit", load_in_8bit=q == "8bit",
                    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            kw["device_map"] = "auto"
        else:
            self._log("No CUDA GPU: loading on CPU in full precision (bitsandbytes needs CUDA).")
            q = "none"
        self._log(f"Loading {name} from {path} (quantization={q})")
        self.tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(str(path), **kw)
        self.name, self.loaded, self.quant = name, True, q
        self._log("Model loaded")
        return self.status()

    def unload(self):
        self.model = self.tok = None
        self.loaded, self.name = False, None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        self._log("Model unloaded")

    def generate(self, prompt: str, max_new_tokens: int = 200) -> str:
        if not self.loaded:
            raise RuntimeError("No model loaded")
        import torch
        msgs = [{"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.tok(text, return_tensors="pt").to(self.model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0][inp["input_ids"].shape[1]:]
        self.last_tps = round(len(new) / max(time.perf_counter() - t0, 1e-6), 2)
        return self.tok.decode(new, skip_special_tokens=True).strip()

    def status(self) -> dict:
        info = {"loaded": self.loaded, "name": self.name, "quantization": self.quant,
                "last_tokens_per_sec": self.last_tps, "gpu": None, "peak_vram_mb": None}
        try:
            import torch
            if torch.cuda.is_available():
                info["gpu"] = torch.cuda.get_device_name(0)
                info["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)  # measured
        except ImportError:
            pass
        if self.loaded:
            info["parameters"] = sum(p.numel() for p in self.model.parameters())
        return info


llm = LLMManager()
