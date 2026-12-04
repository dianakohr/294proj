# TTS factor-adherence check (PLAN 0.3)

Model: Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign. 10 sentences per level; other factors neutral.

| factor | passed | median WER | detail |
|---|---|---|---|
| age | **no** | 0.000 | `{"feature": "age_years", "level_medians": {"young adult": 29.953739047050476, "middle-aged": 37.82598078250885, "older": 36.69300526380539}, "spearman": 0.5, "neighbor_p": [0.002293196040126747, 0.6884118880589414]}` |
| delivery | **no** | 0.000 | `{"p_whisper_voiced": 0.6612075210237622}` |
| emotion | yes | 0.000 | `{"levels": {"fearful": {"dim": "arousal", "p": 0.10614691809616578, "mean": 0.45140025615692136, "neutral_mean": 0.408783882856369}, "sad": {"dim": "valence", "p": 0.33879247897623777, "mean": 0.35328316539525983, "neutral_mean": 0.3924058213829994}, "stern": {"dim": "dominance", "p": 0.0006574723348566069, "mean": 0.6003048837184906, "neutral_mean": 0.5132223576307297}}, "passed_levels": ["stern"` |
| gender | yes | 0.000 | `{"accuracy": {"female": 1.0, "male": 1.0}}` |
| persona | **no** | 0.000 | `{"kruskal_p": {"rate_sps": 0.12336543216969834, "f0_median": 0.9057686850364912, "voiced_frac": 0.7868558748525567, "rms_db": 0.40142935907230437, "age_years": 0.1348661115682241, "p_female": 0.245243296861536}, "note": "no automatic persona measure; confirm by ear"}` |
| pitch | **no** | 0.000 | `{"feature": "f0_median", "level_medians": {"low": 163.94944335735605, "normal": 183.46952207552175, "high": 210.14246673741246}, "spearman": 1.0, "neighbor_p": [0.018781735942949195, 0.09277287538948842]}` |
| rate | yes | 0.000 | `{"feature": "rate_sps", "level_medians": {"slow": 4.377448770847058, "normal": 5.031936438697617, "fast": 5.508870214752568}, "spearman": 1.0, "neighbor_p": [0.044426454239524814, 0.0013827096193757106]}` |
| urgency | yes | 0.000 | `{"p_rate": 0.020396513525361124, "p_loudness": 0.9190137947599369, "p_arousal": 0.032011050641513446, "note": "acoustic/arousal proxy; confirm by ear"}` |

Overall median WER: 0.000