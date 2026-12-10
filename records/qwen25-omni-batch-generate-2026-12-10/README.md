# Batch generate follow-up

User-requested complete Qwen2.5-Omni-7B generate experiments for batch 2, 4, 8.
This is separate from both the PR checkout and the synthetic batch-mask experiments.
No cross-layer mask cache is enabled. No existing service is stopped or changed.

Source copied from Transformers PR commit da1e1c7745fde86cfdaff2f401b7cd47d6c8ce67.
Baseline monkeypatch expands the compact block-distance matrix to B,H,L,L, reproducing the original implementation; candidate uses the PR method unchanged.

Eight natural audio samples are taken in the existing fixed manifest order after its warmup sample; no length selection. Each batch size uses those same eight samples. Natural answer termination, common upper limits, default Talker sampling, fixed seed per A/B pair. One run per mode per group, alternating order. This is offline batch generation, not an online arrival/serving benchmark.

GPU machine root: /home/tzy/q25-generate-batch-dec10.
Model/data restored into this isolated directory. Image: vllm/vllm-omni:nightly (sha256:92d176064ef20733f6025d4b9910b52516cce0434127e237a61102d50dd99bf3).
run.py logs every completed batch immediately, including full-output hashes, audio lengths, stage times, memory, Token2Wav input shapes and observed DiT shapes.

Use report.py after copying measurements.jsonl from the GPU. Inspect failures and parity events before reporting timings. No PR update is part of this experiment.

## Reproduction

Use the published Qwen/Qwen2.5-Omni-7B model at revision ae9e1690543ffd5c0221dc27f79834d0294cba00 and Transformers source at PR commit da1e1c7745fde86cfdaff2f401b7cd47d6c8ce67. The image contains PyTorch 2.14.0+cu130; install kernels==0.19.1 into a separate dependency directory (the image's bundled kernels version does not match this source).

Mount this record directory at /study and the specified Transformers src directory at /study/src. Run prepare.py to download the model and the manifest audio. Set PYTHONPATH=/study/deps:/study/src, use the image's CUDA compatibility libraries on SM120, and run run.py with one GPU. Results are appended immediately to measurements.jsonl; use a fresh results file for each complete repetition. Then run report.py.

prepare.py is archived with an explicit model revision and a dataset revision guard for future reproduction; the actual download was checked against those same revisions in provenance.json.
