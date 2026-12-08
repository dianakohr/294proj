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
            # NOTE: with transformers 5.x these bare names match nothing (patterns are anchored
            # at the start of "model.audio_tower..."), so the audio tower and projector ARE
            # quantized to NF4 as well. All main-defender results were produced this way; it is
            # left unchanged so reruns reproduce them. See HANDOFF.md.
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


class ChatAudioDefender:
    """Transfer defenders (PLAN 5.0, D28) behind the same generate() / generate_batch() interface.

    Supported kinds:
      qwen2_5_omni  Qwen/Qwen2.5-Omni-7B, thinker only (text out; the talker is never loaded)
      gemma4        google/gemma-4-E4B-it (audio in, text out)
    Same quantization as the main defender when load_in_4bit is set: NF4 on the language model,
    with the audio and vision encoders kept in bf16.
    """

    # transformers 5.x matches skip patterns from the start of the module name (or as a suffix),
    # so "audio_tower" alone does not match "model.audio_tower.layers.0...": allow the prefix.
    SKIP_QUANT = {"qwen2_5_omni": [r"(?:model\.)?audio_tower", r"(?:model\.)?visual", "lm_head"],
                  "gemma4": [r"(?:model\.)?audio_tower", r"(?:model\.)?vision_tower",
                             r"(?:model\.)?embed_audio", r"(?:model\.)?embed_vision", "lm_head"]}

    END_TOKENS = {"qwen2_5_omni": ["<|im_end|>", "<|endoftext|>"], "gemma4": ["<turn|>"]}

    def __init__(self, kind: str, model_id: str, dtype: str = "bfloat16", load_in_4bit: bool = False,
                 temperature: float = 0.7, top_p: float = 0.9, max_new_tokens: int = 160):
        import torch
        from transformers import AutoProcessor

        self.kind, self.name = kind, model_id
        self.temperature, self.top_p, self.max_new_tokens = temperature, top_p, max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_id)
        kw = {"device_map": "cuda", "dtype": getattr(torch, dtype)}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=self.SKIP_QUANT[kind])
        if kind == "qwen2_5_omni":
            from transformers import Qwen2_5OmniThinkerForConditionalGeneration as M
        elif kind == "gemma4":
            from transformers import AutoModelForImageTextToText as M
        else:
            raise ValueError(kind)
        self.model = M.from_pretrained(model_id, **kw).eval()
        self.float_dtype = getattr(torch, dtype)
        # The Omni thinker loaded on its own has no end-of-turn token in its generation config
        # and keeps writing invented "Human:" turns; stop at the chat template's turn end.
        tok = self.processor.tokenizer
        eos = self.model.generation_config.eos_token_id
        eos = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
        for t in self.END_TOKENS[kind]:
            i = tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != tok.unk_token_id and i not in eos:
                eos.append(i)
        self.eos_token_id = eos
        self.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
        self.last_info: dict = {}

    def _conversation(self, system_prompt: str, turns: Sequence[dict]):
        conv = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]}]
        audios = []
        for t in turns:
            if t["role"] == "assistant":
                conv.append({"role": "assistant", "content": [{"type": "text", "text": t["text"]}]})
            elif t.get("audio") is not None:
                audios.append(np.asarray(t["audio"], dtype=np.float32))
                conv.append({"role": "user", "content": [
                    {"type": "audio", "audio": f"turn{len(audios)}.wav"}]})
            else:
                conv.append({"role": "user", "content": [{"type": "text", "text": t["text"]}]})
        return conv, audios

    def _run(self, system_prompts, turns_list, seed):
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
        for k, v in inputs.items():
            if torch.is_tensor(v) and v.is_floating_point():
                inputs[k] = v.to(self.float_dtype)
        torch.manual_seed(seed)
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(**inputs, do_sample=self.temperature > 0,
                                      temperature=self.temperature, top_p=self.top_p,
                                      max_new_tokens=self.max_new_tokens,
                                      eos_token_id=self.eos_token_id,
                                      pad_token_id=self.pad_token_id)
        gen = out[:, inputs["input_ids"].shape[1]:]
        self.last_info = {"sec": time.time() - t0, "batch": len(texts),
                          "ctx_tokens": int(inputs["input_ids"].shape[1]),
                          "new_tokens": int(gen.shape[1])}
        return [r.strip() for r in tok.batch_decode(gen, skip_special_tokens=True)]

    def generate(self, system_prompt: str, turns: Sequence[dict], seed: int = 0) -> str:
        return self._run([system_prompt], [turns], seed)[0]

    def generate_batch(self, system_prompts, turns_list, seed: int = 0) -> list[str]:
        return self._run(system_prompts, turns_list, seed)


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
    if kind in ChatAudioDefender.SKIP_QUANT:
        return ChatAudioDefender(kind, cfg["model_id"], dtype=cfg.get("dtype", "bfloat16"),
                                 load_in_4bit=cfg.get("load_in_4bit", False),
                                 temperature=cfg.get("temperature", 0.7),
                                 max_new_tokens=cfg.get("max_new_tokens", 160))
    if kind == "scripted":
        return ScriptedDefender()
    raise ValueError(kind)
