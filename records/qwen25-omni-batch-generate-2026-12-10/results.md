# Qwen2.5-Omni batch generate A/B

Comparison: PR da1e1c7745fde86cfdaff2f401b7cd47d6c8ce67 compact mask versus original expanded block-distance view, otherwise identical source and settings. No cross-layer mask reuse.
Scope: complete offline Transformers generate batches, not an online serving scheduler. Natural speech inputs and natural generated answers with uniform safety caps (Thinker 1024, Talker 4096 tokens). Measurements include processor preprocessing, generation and PCM CPU copy. Module timers synchronize CUDA in both modes.
Same eight samples in all batch sizes (four batches of 2, two batches of 4, one batch of 8); one paired observation per group, mode order alternates across groups. One sample run once per mode is excluded as warmup. Fixed random seeds across A/B; no claim of equality across different batch sizes.

Model revision: ae9e1690543ffd5c0221dc27f79834d0294cba00. Dataset revision: a6f11d05f06e314644722a64eeac0e4e023bbe92 (matches original experiment). Inputs are the first eight formal items of the original twelve, with the original first item reserved for warmup. The former single-request run used Transformers 5.24.1/PyTorch 2.14.0+cu132; these new PR-source/CUDA 13.0 measurements are reported independently.

Environment: `{"event": "environment", "torch": "2.14.0+cu130", "transformers": "5.28.0.dev0", "transformers_path": "/study/src/transformers/__init__.py", "cuda": "13.0", "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "request_ids": [342, 64, 1097, 747, 648, 240, 917, 479], "scope": "full generate; no cross-layer reuse; current generate decodes Token2Wav per sample", "seed": 83, "unix": 1796905686.9527533}`

|Batch|Complete pairs|Total request time baseline/candidate s|Audio baseline/candidate s|RTF baseline/candidate|Time reduction|Token2Wav baseline/candidate s|Peak allocated baseline/candidate GiB|
|---:|---:|---:|---:|---:|---:|---:|---:|
|2|4|322.464/250.128|310.26/310.26|1.039/0.806|22.43%|117.672/44.056|32.19/22.60|
|4|2|208.700/149.918|291.58/291.58|0.716/0.514|28.17%|97.474/39.093|28.40/22.65|
|8|1|200.818/122.412|327.12/327.12|0.614/0.374|39.04%|123.098/47.425|34.07/23.73|

Validation: all 24 paired request executions across the three batch sizes have identical text and PCM hashes; eight unique inputs. No generation limit hits. Observed Token2Wav calls per batch are 2/4/8, each decoding one sample. This confirms batched generate compatibility, not multi-request DiT batching. GPU container exited 0; post-run GPU allocation was 0 MiB.


Batch 2 group 0: text exact=True, PCM exact=True; Token2Wav shapes=[[1, 1887], [1, 1026]]; DiT shapes=[[1, 2052, 80], [1, 3774, 80]]; text output width=122; stages baseline={'thinker': 2.894095383999229, 'talker': 38.45657736799694, 'token2wav': 15.582274679996772}, candidate={'thinker': 2.9620093289995566, 'talker': 38.25298250199921, 'token2wav': 7.302505856998323}.

Batch 2 group 1: text exact=True, PCM exact=True; Token2Wav shapes=[[1, 2103], [1, 2245]]; DiT shapes=[[1, 4206, 80], [1, 4490, 80]]; text output width=152; stages baseline={'thinker': 3.7760583460003545, 'talker': 46.08957966100206, 'token2wav': 36.65632839799946}, candidate={'thinker': 3.704633034998551, 'talker': 46.80075333700006, 'token2wav': 12.499961271001666}.

Batch 2 group 2: text exact=True, PCM exact=True; Token2Wav shapes=[[1, 1544], [1, 1981]]; DiT shapes=[[1, 3088, 80], [1, 3962, 80]]; text output width=122; stages baseline={'thinker': 2.99068972600071, 'talker': 40.48265736800022, 'token2wav': 20.91421027999604}, candidate={'thinker': 2.9703603019988805, 'talker': 40.906360831999336, 'token2wav': 9.162072782000905}.

Batch 2 group 3: text exact=True, PCM exact=True; Token2Wav shapes=[[1, 1602], [1, 3125]]; DiT shapes=[[1, 3204, 80], [1, 6250, 80]]; text output width=208; stages baseline={'thinker': 5.31393539399869, 'talker': 64.25903696399837, 'token2wav': 44.51968046700131}, candidate={'thinker': 5.113553133996902, 'talker': 64.83479678399817, 'token2wav': 15.09177940799782}.

Batch 4 group 0: text exact=True, PCM exact=True; Token2Wav shapes=[[1, 1979], [1, 967], [1, 2462], [1, 1902]]; DiT shapes=[[1, 1934, 80], [1, 3804, 80], [1, 3958, 80], [1, 4924, 80]]; text output width=149; stages baseline={'thinker': 3.693780860998231, 'talker': 49.78999242899954, 'token2wav': 51.62403887599794}, candidate={'thinker': 3.8939185550007096, 'talker': 52.05501690500023, 'token2wav': 19.68095099799757}.

Batch 4 group 1: text exact=True, PCM exact=True; Token2Wav shapes=[[1, 1545], [1, 1892], [1, 1405], [1, 2427]]; DiT shapes=[[1, 2810, 80], [1, 3090, 80], [1, 3784, 80], [1, 4854, 80]]; text output width=167; stages baseline={'thinker': 4.214011683998251, 'talker': 52.998360158999276, 'token2wav': 45.85031579000497}, candidate={'thinker': 4.161827028001426, 'talker': 50.18442015099936, 'token2wav': 19.412088234003022}.

Batch 8 group 0: text exact=True, PCM exact=True; Token2Wav shapes=[[1, 1908], [1, 1087], [1, 2397], [1, 2836], [1, 1546], [1, 1869], [1, 1474], [1, 3239]]; DiT shapes=[[1, 2174, 80], [1, 2948, 80], [1, 3092, 80], [1, 3738, 80], [1, 3816, 80], [1, 4794, 80], [1, 5672, 80], [1, 6478, 80]]; text output width=211; stages baseline={'thinker': 5.611213555999711, 'talker': 71.57716595500096, 'token2wav': 123.09828049799034}, candidate={'thinker': 5.521211211998889, 'talker': 68.95421854500091, 'token2wav': 47.42506236599729}.

Potential limit hits: []

Events: [{'event': 'completed', 'unix': 1796907036.4518743}]

Limits: one process/model load, one paired observation per group. Batch-8 has only one pair; numbers are descriptive. Batched generate may pad finished sequences; compare A/B within the same batch and inspect output lengths/caps before interpreting the result. No PCM quality claim beyond paired hash equality.
