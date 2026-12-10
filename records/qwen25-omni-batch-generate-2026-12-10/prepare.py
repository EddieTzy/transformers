import json, urllib.request, time
from pathlib import Path
from huggingface_hub import snapshot_download, HfApi
root=Path('/study')
assert HfApi().dataset_info('tencent/WildSpeech-Bench').sha == 'a6f11d05f06e314644722a64eeac0e4e023bbe92', 'Dataset revision changed; retrieve the recorded revision before comparing inputs'
snapshot_download('Qwen/Qwen2.5-Omni-7B',revision='ae9e1690543ffd5c0221dc27f79834d0294cba00',local_dir=str(root/'model'),ignore_patterns=['*.md','*.pdf','.gitattributes'])
print('MODEL_READY',flush=True)
rows=json.loads((root/'manifest.json').read_text())
for r in rows:
 target=root/r['path']
 if target.exists():continue
 url=f"https://datasets-server.huggingface.co/rows?dataset=tencent%2FWildSpeech-Bench&config=default&split=train&offset={r['id']}&length=1"
 for trial in range(5):
  try:
   row=json.load(urllib.request.urlopen(url,timeout=60))['rows'][0]['row']
   urllib.request.urlretrieve(row['audio'][0]['src'],target)
   print('AUDIO_READY',r['id'],flush=True)
   break
  except Exception:
   if trial==4:raise
   time.sleep(3)
print('PREPARED',flush=True)
