### Batched `generate()` benchmark

An additional run used the first eight formal audio inputs from the original manifest, with the same model and dataset revisions. All three batch sizes used those same eight spoken inputs. This run used the submitted source at `da1e1c7` (Transformers 5.28.0.dev0), PyTorch 2.14.0+cu130 and a single RTX PRO 6000 Blackwell Server Edition (96 GB); it is reported separately from the earlier software environment.

The only A/B change was the expanded block-distance view versus this PR's compact view. Both paths used matched seeds, greedy Thinker and default Talker sampling, natural response termination, and common 1,024/4,096-token limits. Complete-request timing includes processor preprocessing, generation and float32 PCM returned to CPU; both arms use CUDA synchronization for stage timing.

| Batch size | Batches per arm | Total wall time, original → broadcast | Time reduction | Total Token2Wav time, original → broadcast |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 322.46 → 250.13 s | 22.4% | 117.67 → 44.06 s |
| 4 | 2 | 208.70 → 149.92 s | 28.2% | 97.47 → 39.09 s |
| 8 | 1 | 200.82 → 122.41 s | 39.0% | 123.10 → 47.43 s |

Each row covers all eight inputs. Peak PyTorch allocated memory was 32.19 → 22.60 GiB, 28.40 → 22.65 GiB and 34.07 → 23.73 GiB for batch sizes 2, 4 and 8, respectively. Generated text tokens and float32 PCM hashes matched for all 24 paired requests across the three batch sizes. No generation limit was reached.

This is offline batched `generate()`, with Thinker/Talker batched and Token2Wav still decoding one sample per call (2/4/8 calls per batch). It does not measure multi-request DiT batching or an online serving scheduler. Different batch sizes generated different response lengths, so comparisons are within each row. Each batch ran once per arm in one warmed process; batch 8 has only one pair. No cross-layer mask reuse was enabled.

[Batch reproduction script, manifest, raw measurements and validation](https://github.com/EddieTzy/transformers/tree/d49359cb5b65447673b2e7f0a4bfd41dd54987e3/records/qwen25-omni-batch-generate-2026-12-10)

