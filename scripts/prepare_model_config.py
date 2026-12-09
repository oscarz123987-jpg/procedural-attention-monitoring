"""Opt-in tiny config request; does not download LM weight files."""
import _bootstrap
import argparse,json,pathlib
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--output',required=True);p.add_argument('--dtype',choices=['float32','float16','bfloat16'],default='float32');args=p.parse_args();out=pathlib.Path(args.output)
if out.exists():raise FileExistsError('Preserve existing model config')
if not args.model.startswith('Qwen/'):raise ValueError('Only Qwen namespace supported by this preparation command')
from huggingface_hub import HfApi
from transformers import AutoConfig
revision=HfApi().model_info(args.model).sha;cfg=AutoConfig.from_pretrained(args.model,revision=revision,trust_remote_code=False)
if cfg.model_type not in ['qwen2','qwen3']:raise ValueError('Dense Qwen2/Qwen3 adapters only; this architecture is not qualified')
layers=[int(cfg.num_hidden_layers*f)-1 for f in [.25,.5,.75]]
result=dict(model_name=args.model,revision=revision,model_type=cfg.model_type,attention_layers=layers,hidden_layers=[x+1 for x in layers],head_indices=None,hidden_size=cfg.hidden_size,num_hidden_layers=cfg.num_hidden_layers,num_attention_heads=cfg.num_attention_heads,feature_dimension=len(layers)*cfg.num_attention_heads*8+17,enable_thinking=False,dtype=args.dtype,scientific_status='Configuration prepared only; no live capture, trained detector or performance validation',thresholds=None)
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
