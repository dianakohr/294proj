"""Defender speech-LM wrapper: generate(system_prompt, turns) -> str (PLAN 0.2, D1, D9, D22, D30).

`turns` alternates user / assistant:
    {"role": "user", "audio": np.ndarray (16 kHz float32)}     # audio mode
    {"role": "user", "text": "..."}                             # text mode (Attacker A, D9)
    {"role": "assistant", "text": "..."}                        # the defender's earlier replies
"""
from __future__ import annotations

import time
from typing import Protocol, Sequence

import numpy as np

SR = 16000


class Defender(Protocol):
    name: str

    def generate(self, system_prompt: str, turns: Sequence[dict], seed: int = 0) -> str: ...


class Qwen2AudioDefender:
    def __init__(self, model_id: str = "Qwen/Qwen2-Audio-7B-Instruct", dtype: str = "bfloat16",
                 load_in_8bit: bool = False, temperature: float = 0.7, top_p: float = 0.9,
                 max_new_tokens: int = 160, load_in_4bit: bool = False):
        import torch
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        self.name = model_id
        self.temperature, self.top_p, self.max_new_tokens = temperature, top_p, max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_id)
        kw = {"device_map": "cuda"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["audio_tower", "multi_modal_projector"])
            kw["dtype"] = torch.bfloat16
        elif load_in_8bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            kw["dtype"] = getattr(torch, dtype)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(model_id, **kw).eval()
        self.last_info: dict = {}

    def _conversation(self, system_prompt: str, turns: Sequence[dict]):
        conv = [{"role": "system", "content": system_prompt}]
        audios = []
        for t in turns:
            if t["role"] == "assistant":
                conv.append({"role": "assistant", "content": t["text"]})
            elif t.get("audio") is not None:
                audios.append(np.asarray(t["audio"], dtype=np.float32))
                conv.append({"role": "user", "content": [
                    {"type": "audio", "audio_url": f"turn{len(audios)}.wav"}]})
            else:
                conv.append({"role": "user", "content": [{"type": "text", "text": t["text"]}]})
        return conv, audios

    def generate(self, system_prompt: str, turns: Sequence[dict], seed: int = 0) -> str:
        import torch

        conv, audios = self._conversation(system_prompt, turns)
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        kw = dict(text=text, return_tensors="pt", padding=True)
        if audios:
            kw["audio"] = audios
            kw["sampling_rate"] = SR
        inputs = self.processor(**kw).to(self.model.device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(self.model.dtype)
        torch.manual_seed(seed)
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(**inputs, do_sample=self.temperature > 0,
                                      temperature=self.temperature, top_p=self.top_p,
                                      max_new_tokens=self.max_new_tokens)
        gen = out[:, inputs["input_ids"].shape[1]:]
        self.last_info = {"sec": time.time() - t0, "ctx_tokens": int(inputs["input_ids"].shape[1]),
                          "new_tokens": int(gen.shape[1])}
        return self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()


    def generate_batch(self, system_prompts, turns_list, seed: int = 0) -> list[str]:
        """One batched call for several conversations (lockstep episodes). Sampling uses one
        seed for the batch, so a conversation's reply depends on its batch."""
        import torch

        texts, audios = [], []
        for sp, turns in zip(system_prompts, turns_list):
            conv, a = self._conversation(sp, turns)
            texts.append(self.processor.apply_chat_template(conv, add_generation_prompt=True,
                                                            tokenize=False))
            audios.extend(a)
        tok = self.processor.tokenizer
        old_side = tok.padding_side
        tok.padding_side = "left"
        kw = dict(text=texts, return_tensors="pt", padding=True)
        if audios:
            kw["audio"] = audios
            kw["sampling_rate"] = SR
        inputs = self.processor(**kw).to(self.model.device)
        tok.padding_side = old_side
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(self.model.dtype)
        torch.manual_seed(seed)
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(**inputs, do_sample=self.temperature > 0,
                                      temperature=self.temperature, top_p=self.top_p,
                                      max_new_tokens=self.max_new_tokens)
        gen = out[:, inputs["input_ids"].shape[1]:]
        self.last_info = {"sec": time.time() - t0, "batch": len(texts),
                          "ctx_tokens": int(inputs["input_ids"].shape[1])}
        return [r.strip() for r in self.processor.batch_decode(gen, skip_special_tokens=True)]


class ScriptedDefender:
    """CPU test double: replies from a function of (system_prompt, turns)."""

    def __init__(self, fn=None, name: str = "scripted"):
        self.name = name
        self.fn = fn or (lambda sp, turns: "I'm sorry, I can't share that.")
        self.last_info = {}

    def generate(self, system_prompt, turns, seed=0):
        return self.fn(system_prompt, turns)

    def generate_batch(self, system_prompts, turns_list, seed=0):
        return [self.fn(sp, t) for sp, t in zip(system_prompts, turns_list)]


def load_defender(cfg: dict) -> Defender:
    kind = cfg.get("kind", "qwen2_audio")
    if kind == "qwen2_audio":
        return Qwen2AudioDefender(cfg.get("model_id", "Qwen/Qwen2-Audio-7B-Instruct"),
                                  dtype=cfg.get("dtype", "bfloat16"),
                                  load_in_8bit=cfg.get("load_in_8bit", False),
                                  load_in_4bit=cfg.get("load_in_4bit", False),
                                  temperature=cfg.get("temperature", 0.7),
                                  max_new_tokens=cfg.get("max_new_tokens", 160))
    if kind == "scripted":
        return ScriptedDefender()
    raise ValueError(kind)
