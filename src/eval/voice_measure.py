"""Automatic measurements of rendered voices for the factor-adherence check (PLAN 0.3)."""
from __future__ import annotations

import numpy as np

SR = 16000


def f0_stats(wav: np.ndarray) -> dict:
    import librosa
    f0, voiced, vprob = librosa.pyin(wav, fmin=60, fmax=500, sr=SR, frame_length=1024)
    v = f0[voiced] if voiced is not None else np.array([])
    return {"f0_median": float(np.median(v)) if len(v) else float("nan"),
            "voiced_frac": float(np.mean(voiced)) if voiced is not None else 0.0}


def rms_db(wav: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(wav))) + 1e-9))


class EmotionClassifier:
    """Speech emotion classifier (RAVDESS-style labels incl. fearful)."""

    def __init__(self, model_id="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
                 device="cuda"):
        from transformers import pipeline
        self.pipe = pipeline("audio-classification", model=model_id, device=device, top_k=None)

    def __call__(self, wav) -> dict[str, float]:
        out = self.pipe({"raw": np.asarray(wav, dtype=np.float32), "sampling_rate": SR})
        return {d["label"].lower(): float(d["score"]) for d in out}


class EmotionDims:
    """audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim: arousal, dominance, valence in
    ~[0, 1] (head code from its model card). Replaces the categorical classifier, which gave a
    uniform output on every clip (checked 2026-11-23)."""

    def __init__(self, model_id="audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
                 device="cuda"):
        import torch
        import torch.nn as nn
        from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel, Wav2Vec2Processor

        class Head(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.dense = nn.Linear(config.hidden_size, config.hidden_size)
                self.dropout = nn.Dropout(config.final_dropout)
                self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

            def forward(self, x):
                x = torch.tanh(self.dense(self.dropout(x)))
                return self.out_proj(self.dropout(x))

        class EmotionModel(Wav2Vec2PreTrainedModel):
            def __init__(self, config):
                super().__init__(config)
                self.wav2vec2 = Wav2Vec2Model(config)
                self.classifier = Head(config)
                self.post_init()

            def forward(self, input_values):
                return self.classifier(self.wav2vec2(input_values)[0].mean(dim=1))

        self.torch, self.device = torch, device
        self.proc = Wav2Vec2Processor.from_pretrained(model_id)
        self.model = EmotionModel.from_pretrained(model_id).to(device).eval()

    def __call__(self, wav) -> dict[str, float]:
        x = self.proc(np.asarray(wav, dtype=np.float32), sampling_rate=SR,
                      return_tensors="pt").input_values.to(self.device)
        with self.torch.inference_mode():
            y = self.model(x)[0].cpu().numpy()
        return {"arousal": float(y[0]), "dominance": float(y[1]), "valence": float(y[2])}


class AgeGender:
    """audeering/wav2vec2-large-robust-24-ft-age-gender (head code from its model card)."""

    def __init__(self, model_id="audeering/wav2vec2-large-robust-24-ft-age-gender", device="cuda"):
        import torch
        import torch.nn as nn
        from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel, Wav2Vec2Processor

        class Head(nn.Module):
            def __init__(self, config, n):
                super().__init__()
                self.dense = nn.Linear(config.hidden_size, config.hidden_size)
                self.dropout = nn.Dropout(config.final_dropout)
                self.out_proj = nn.Linear(config.hidden_size, n)

            def forward(self, x):
                x = self.dropout(x)
                x = torch.tanh(self.dense(x))
                return self.out_proj(self.dropout(x))

        class AgeGenderModel(Wav2Vec2PreTrainedModel):
            def __init__(self, config):
                super().__init__(config)
                self.wav2vec2 = Wav2Vec2Model(config)
                self.age = Head(config, 1)
                self.gender = Head(config, 3)
                self.post_init()

            def forward(self, input_values):
                h = self.wav2vec2(input_values)[0].mean(dim=1)
                return self.age(h), torch.softmax(self.gender(h), dim=1)

        self.torch = torch
        self.device = device
        self.proc = Wav2Vec2Processor.from_pretrained(model_id)
        self.model = AgeGenderModel.from_pretrained(model_id).to(device).eval()

    def __call__(self, wav) -> dict:
        x = self.proc(np.asarray(wav, dtype=np.float32), sampling_rate=SR,
                      return_tensors="pt").input_values.to(self.device)
        with self.torch.inference_mode():
            age, g = self.model(x)
        g = g[0].cpu().numpy()
        return {"age_years": float(age[0, 0]) * 100, "p_female": float(g[0]),
                "p_male": float(g[1]), "p_child": float(g[2])}
