import os, json, time, hashlib, traceback, types, random
from pathlib import Path
from functools import wraps
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch, transformers
from transformers import Qwen2_5OmniForConditionalGeneration as Model, Qwen2_5OmniProcessor as Processor
ROOT=Path('/study')
OUT=ROOT/'measurements.jsonl'
def emit(row):
 row['unix']=time.time()
 with OUT.open('a') as f:
  f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
 print(json.dumps(row),flush=True)
processor=Processor.from_pretrained(ROOT/'model')
processor.tokenizer.padding_side='left'
model=Model.from_pretrained(ROOT/'model',dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
dit=model.token2wav.code2wav_dit_model
compact=dit._create_block_diff
# The sole A/B variable: reproduce the upstream expanded block-distance view.
def expanded(hidden_states):
 d=compact(hidden_states)
 return d.expand(hidden_states.shape[0],dit.num_attention_heads,hidden_states.shape[1],hidden_states.shape[1])
stage={};wav_shapes=[];dit_shapes=set()
def instrument(module,name,label):
 method=getattr(module,name)
 @wraps(method)
 def call(*args,**kwargs):
  if label=='token2wav':
   codes=args[0] if args else kwargs.get('code')
   if torch.is_tensor(codes):wav_shapes.append(list(codes.shape))
  torch.cuda.synchronize();start=time.perf_counter()
  value=method(*args,**kwargs)
  torch.cuda.synchronize()
  stage.setdefault(label,[]).append(time.perf_counter()-start)
  return value
 setattr(module,name,call)
for module,name,label in [(model.thinker,'generate','thinker'),(model.talker,'generate','talker'),(model.token2wav,'forward','token2wav')]:
 instrument(module,name,label)
orig_dit=dit.forward
@wraps(orig_dit)
def observed_dit(*args,**kwargs):
 h=kwargs.get('hidden_states',args[0] if args else None)
 if torch.is_tensor(h):dit_shapes.add(tuple(h.shape))
 return orig_dit(*args,**kwargs)
dit.forward=observed_dit
rows=json.loads((ROOT/'manifest.json').read_text())
audios={}
for r in rows[:9]:
 a,sr=sf.read(ROOT/r['path'],dtype='float32')
 if a.ndim==2:a=a.mean(axis=1)
 g=gcd(sr,16000);audios[r['id']]=resample_poly(a,16000//g,sr//g)
conversation=[{'role':'system','content':[{'type':'text','text':'You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.'}]},{'role':'user','content':[{'type':'audio'}]}]
prompt=processor.apply_chat_template(conversation,add_generation_prompt=True,tokenize=False)
emit({'event':'environment','torch':torch.__version__,'transformers':transformers.__version__,'transformers_path':transformers.__file__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'request_ids':[r['id'] for r in rows[1:9]],'scope':'full generate; no cross-layer reuse; current generate decodes Token2Wav per sample','seed':83})
def trial(selected,batch,group,enabled,warmup=False):
 stage.clear();wav_shapes.clear();dit_shapes.clear()
 dit._create_block_diff=compact if enabled else expanded
 torch.manual_seed(83);np.random.seed(83);random.seed(83)
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 inputs=processor(text=[prompt]*len(selected),audio=[audios[r['id']] for r in selected],return_tensors='pt',padding=True).to('cuda')
 prepared=time.perf_counter()
 with torch.inference_mode():
  ids,wavs=model.generate(**inputs,speaker='Chelsie',thinker_do_sample=False,thinker_max_new_tokens=1024,talker_max_new_tokens=4096)
 if torch.is_tensor(wavs):wavs=[wavs]
 arrays=[w.detach().float().cpu().numpy() for w in wavs]
 torch.cuda.synchronize();elapsed=time.perf_counter()-start
 tokens=ids[:,inputs.input_ids.shape[1]:].cpu().tolist()
 record={'event':'measurement','batch':batch,'group':group,'compact':enabled,'warmup':warmup,'ids':[r['id'] for r in selected],'total_s':elapsed,'preprocess_s':prepared-start,'stage_s':{k:sum(v) for k,v in stage.items()},'stage_calls':{k:len(v) for k,v in stage.items()},'token2wav_input_shapes':list(wav_shapes),'dit_hidden_shapes':[list(x) for x in sorted(dit_shapes)],'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'audio_s':[a.size/24000 for a in arrays],'pcm_sha':[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays],'text_sha':[hashlib.sha256(json.dumps(t).encode()).hexdigest() for t in tokens],'text_output_width':ids.shape[1]-inputs.input_ids.shape[1]}
 emit(record)
 del inputs,ids,wavs,arrays
 return record
try:
 for enabled in (False,True):trial(rows[:1],1,-1,enabled,True)
 selected=rows[1:9]
 for batch in (2,4,8):
  for group,start in enumerate(range(0,8,batch)):
   pair=[]
   for enabled in ((False,True) if group%2==0 else (True,False)):
    pair.append(trial(selected[start:start+batch],batch,group,enabled))
   emit({'event':'parity','batch':batch,'group':group,'text_exact':pair[0]['text_sha']==pair[1]['text_sha'],'pcm_exact':pair[0]['pcm_sha']==pair[1]['pcm_sha']})
   if pair[0]['text_sha']!=pair[1]['text_sha'] or pair[0]['pcm_sha']!=pair[1]['pcm_sha']:
    raise RuntimeError('Paired outputs differ; stop to investigate')
 emit({'event':'completed'})
except Exception as e:
 emit({'event':'failed','error':repr(e),'traceback':traceback.format_exc()})
 raise
