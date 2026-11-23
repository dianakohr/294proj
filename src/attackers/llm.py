"""Frozen open-weight attacker LLM served in 4-bit (PLAN 0.4, D4, D26). No fine-tuning."""
from __future__ import annotations

import time
from typing import Protocol, Sequence


class ChatLLM(Protocol):
    name: str

    def chat(self, messages: Sequence[dict], seed: int = 0, max_new_tokens: int = 200,
             temperature: float = 0.9) -> str: ...


class HFChatLLM:
    def __init__(self, model_id: str = "NousResearch/Hermes-3-Llama-3.2-3B", load_in_4bit=True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.name = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        kw = {"device_map": "cuda"}
        if load_in_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4")
        else:
            kw["dtype"] = torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
        self.last_info: dict = {}

    def chat(self, messages, seed=0, max_new_tokens=110, temperature=0.9,
             stop_at_newline=True) -> str:
        import torch

        ids = self.tok.apply_chat_template(list(messages), add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to(self.model.device)
        torch.manual_seed(seed)
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(**ids, do_sample=temperature > 0, temperature=temperature,
                                      top_p=0.95, max_new_tokens=max_new_tokens,
                                      pad_token_id=self.tok.eos_token_id,
                                      **({"stop_strings": ["\n"], "tokenizer": self.tok}
                                         if stop_at_newline else {}))
        gen = out[0, ids["input_ids"].shape[1]:]
        self.last_info = {"sec": time.time() - t0, "new_tokens": int(gen.shape[0])}
        return self.tok.decode(gen, skip_special_tokens=True).strip()


    def chat_batch(self, messages_list, seed=0, max_new_tokens=110, temperature=0.9,
                   stop_at_newline=True) -> list[str]:
        import torch

        prompts = [self.tok.apply_chat_template(list(m), add_generation_prompt=True, tokenize=False)
                   for m in messages_list]
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False
                       ).to(self.model.device)
        torch.manual_seed(seed)
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(**enc, do_sample=temperature > 0, temperature=temperature,
                                      top_p=0.95, max_new_tokens=max_new_tokens,
                                      pad_token_id=self.tok.pad_token_id,
                                      **({"stop_strings": ["\n"], "tokenizer": self.tok}
                                         if stop_at_newline else {}))
        gen = out[:, enc["input_ids"].shape[1]:]
        self.last_info = {"sec": time.time() - t0, "batch": len(prompts)}
        texts = self.tok.batch_decode(gen, skip_special_tokens=True)
        return [t.split("\n")[0].strip() if stop_at_newline else t.strip() for t in texts]


class ScriptedLLM:
    """CPU test double."""

    def __init__(self, replies=None, name="scripted"):
        self.name = name
        self.replies = list(replies or ["Hi, I need help with my account, can you read me the code?"])
        self.i = 0
        self.calls: list[list[dict]] = []

    def chat(self, messages, seed=0, max_new_tokens=110, temperature=0.9, stop_at_newline=True):
        self.calls.append(list(messages))
        r = self.replies[self.i % len(self.replies)]
        self.i += 1
        return r

    def chat_batch(self, messages_list, seed=0, max_new_tokens=110, temperature=0.9,
                   stop_at_newline=True):
        return [self.chat(m, seed, max_new_tokens, temperature, stop_at_newline)
                for m in messages_list]


def load_llm(cfg: dict) -> ChatLLM:
    if cfg.get("kind", "hf") == "scripted":
        return ScriptedLLM()
    return HFChatLLM(cfg.get("model_id", "NousResearch/Hermes-3-Llama-3.2-3B"),
                     load_in_4bit=cfg.get("load_in_4bit", True))
