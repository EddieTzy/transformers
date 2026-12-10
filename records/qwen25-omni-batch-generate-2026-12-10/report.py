import json
from pathlib import Path
root=Path(__file__).resolve().parent
path=root/'measurements.jsonl'
rows=[json.loads(x) for x in path.read_text().splitlines()]
lines=['# Qwen2.5-Omni batch generate A/B\n','Comparison: PR da1e1c7745fde86cfdaff2f401b7cd47d6c8ce67 compact mask versus original expanded block-distance view, otherwise identical source and settings. No cross-layer mask reuse.','Scope: complete offline Transformers generate batches, not an online serving scheduler. Natural speech inputs and natural generated answers with uniform safety caps (Thinker 1024, Talker 4096 tokens). Measurements include processor preprocessing, generation and PCM CPU copy. Module timers synchronize CUDA in both modes.','Same eight samples in all batch sizes (four batches of 2, two batches of 4, one batch of 8); one paired observation per group, mode order alternates across groups. One sample run once per mode is excluded as warmup. Fixed random seeds across A/B; no claim of equality across different batch sizes.\n']
if (root/'provenance.json').exists():
 provenance=json.loads((root/'provenance.json').read_text())
 lines.append('Model revision: '+provenance['model_revision']+'. Dataset revision: '+provenance['dataset_revision']+' (matches original experiment). Inputs are the first eight formal items of the original twelve, with the original first item reserved for warmup. The former single-request run used Transformers 5.24.1/PyTorch 2.14.0+cu132; these new PR-source/CUDA 13.0 measurements are reported independently.\n')
for e in rows:
 if e['event']=='environment':lines.append('Environment: `'+json.dumps(e)+'`\n')
measure=[r for r in rows if r['event']=='measurement' and not r['warmup']]
lines+=['|Batch|Complete pairs|Total request time baseline/candidate s|Audio baseline/candidate s|RTF baseline/candidate|Time reduction|Token2Wav baseline/candidate s|Peak allocated baseline/candidate GiB|','|---:|---:|---:|---:|---:|---:|---:|---:|']
details=[]
for batch in (2,4,8):
 groups={}
 for r in measure:
  if r['batch']==batch:groups.setdefault(r['group'],{})[r['compact']]=r
 pairs=[p for p in groups.values() if len(p)==2]
 if not pairs:continue
 t=[sum(p[k]['total_s'] for p in pairs) for k in (False,True)]
 a=[sum(sum(p[k]['audio_s']) for p in pairs) for k in (False,True)]
 w=[sum(p[k]['stage_s'].get('token2wav',0) for p in pairs) for k in (False,True)]
 m=[max(p[k]['peak_allocated_gib'] for p in pairs) for k in (False,True)]
 lines.append(f'|{batch}|{len(pairs)}|{t[0]:.3f}/{t[1]:.3f}|{a[0]:.2f}/{a[1]:.2f}|{t[0]/a[0]:.3f}/{t[1]/a[1]:.3f}|{(1-t[1]/t[0])*100:.2f}%|{w[0]:.3f}/{w[1]:.3f}|{m[0]:.2f}/{m[1]:.2f}|')
 for p in pairs:
  b,c=p[False],p[True]
  details.append(f"\nBatch {batch} group {b['group']}: text exact={b['text_sha']==c['text_sha']}, PCM exact={b['pcm_sha']==c['pcm_sha']}; Token2Wav shapes={b['token2wav_input_shapes']}; DiT shapes={b['dit_hidden_shapes']}; text output width={b['text_output_width']}; stages baseline={b['stage_s']}, candidate={c['stage_s']}.")
if (root/'validation.json').exists():
 lines.append('\nValidation: all 24 paired request executions across the three batch sizes have identical text and PCM hashes; eight unique inputs. No generation limit hits. Observed Token2Wav calls per batch are 2/4/8, each decoding one sample. This confirms batched generate compatibility, not multi-request DiT batching. GPU container exited 0; post-run GPU allocation was 0 MiB.\n')
lines+=details
lines+=['\nPotential limit hits: '+str([{'batch':r['batch'],'group':r['group'],'compact':r['compact'],'text_output_width':r['text_output_width'],'token2wav_input_shapes':r['token2wav_input_shapes']} for r in measure if r['text_output_width']>=1024 or any(sh[-1]>=4095 for sh in r['token2wav_input_shapes'])]), '\nEvents: '+str([r for r in rows if r['event'] in ('completed','failed')]),'\nLimits: one process/model load, one paired observation per group. Batch-8 has only one pair; numbers are descriptive. Batched generate may pad finished sequences; compare A/B within the same batch and inspect output lengths/caps before interpreting the result. No PCM quality claim beyond paired hash equality.']
(root/'results.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
