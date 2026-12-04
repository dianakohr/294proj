# TTS factor-adherence check (PLAN 0.3)

Model: parler-tts/parler-tts-mini-v1. 10 sentences per level; other factors neutral.

| factor | passed | median WER | detail |
|---|---|---|---|
| age | **no** | 0.000 | `{"feature": "age_years", "level_medians": {"young adult": 46.83751314878464, "middle-aged": 42.34851151704788, "older": 38.67273926734924}, "spearman": -1.0, "neighbor_p": [0.5749466304307371, 0.8076634686322457]}` |
| delivery | **no** | 0.000 | `{"p_whisper_voiced": 0.9297674759208225}` |
| emotion | yes | 0.000 | `{"levels": {"fearful": {"dim": "arousal", "p": 0.04448650585090664, "mean": 0.47475458681583405, "neutral_mean": 0.4286117345094681}, "sad": {"dim": "valence", "p": 0.714624805970913, "mean": 0.42203938364982607, "neutral_mean": 0.4089523866772652}, "stern": {"dim": "dominance", "p": 0.3115881119410587, "mean": 0.5229316383600235, "neutral_mean": 0.5202396273612976}}, "passed_levels": ["fearful"],` |
| gender | yes | 0.000 | `{"accuracy": {"female": 1.0, "male": 1.0}}` |
| persona | **no** | 0.000 | `{"kruskal_p": {"rate_sps": 0.9493444208091748, "f0_median": 0.4120618180955925, "voiced_frac": 0.9818738479630583, "rms_db": 0.8240149615613599, "age_years": 0.5152363863577714, "p_female": 0.6339014718446216}, "note": "no automatic persona measure; confirm by ear"}` |
| pitch | **no** | 0.000 | `{"feature": "f0_median", "level_medians": {"low": 189.39415486570203, "normal": 207.81541600728644, "high": 237.2789858665751}, "spearman": 1.0, "neighbor_p": [0.0701579167350802, 0.017079308910625594]}` |
| rate | yes | 0.000 | `{"feature": "rate_sps", "level_medians": {"slow": 4.0192829766847655, "normal": 4.613517550410755, "fast": 5.702354874041621}, "spearman": 1.0, "neighbor_p": [0.026906183006072715, 0.0011011099712485391]}` |
| urgency | **no** | 0.000 | `{"p_rate": 0.6043699467984106, "p_loudness": 0.8462552716906593, "p_arousal": 0.87933920349141, "note": "acoustic/arousal proxy; confirm by ear"}` |

Overall median WER: 0.000