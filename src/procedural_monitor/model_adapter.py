"""Opt-in Hugging Face eager replay. No imports or model downloads at package import."""
from dataclasses import dataclass
import numpy as np
from .attention_features import extract,prompt_covariates
from .token_regions import masks,landmarks

@dataclass(frozen=True)
class AdapterSpec:
    model_name:str
    revision:str
    attention_layers:tuple
    hidden_layers:tuple
    head_indices:tuple|None=None
    max_sequence_tokens:int=1024
    model_type:str='qwen2'
    enable_thinking:bool=False
    dtype:str="float32"
    def validate(self,config):
        if self.dtype not in ['float32','float16','bfloat16']:raise ValueError('Unsupported explicit capture dtype')
        if not self.revision or self.revision in ['main','master']:raise ValueError('Pin a resolved model revision before any research capture')
        if config.model_type!=self.model_type:raise ValueError('Architecture mismatch')
        if len(self.attention_layers)!=len(self.hidden_layers) or any(h!=a+1 for a,h in zip(self.attention_layers,self.hidden_layers)):raise ValueError('Hidden-state/block indexing mismatch')
        if len(set(self.attention_layers))!=len(self.attention_layers) or not self.attention_layers or min(self.attention_layers)<0 or max(self.attention_layers)>=config.num_hidden_layers:raise ValueError('Invalid attention layers')
        if self.head_indices is not None and (not self.head_indices or min(self.head_indices)<0 or max(self.head_indices)>=config.num_attention_heads or len(set(self.head_indices))!=len(self.head_indices)):raise ValueError('Invalid query-head indices')
    def feature_dimension(self,config):
        self.validate(config);heads=config.num_attention_heads if self.head_indices is None else len(self.head_indices)
        return 8*heads*len(self.attention_layers)+17

class HFReplayAdapter:
    def __init__(self,spec,device='cpu',allow_download=False,model_path=None):
        import torch
        from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM
        self.spec=spec;self.device=device;self.torch=torch
        location=model_path or spec.model_name
        kw={'revision':spec.revision,'local_files_only':not allow_download,'trust_remote_code':False}
        cfg=AutoConfig.from_pretrained(location,**kw);spec.validate(cfg)
        self.config=cfg;self.tokenizer=AutoTokenizer.from_pretrained(location,**kw)
        self.model=AutoModelForCausalLM.from_pretrained(location,**kw,torch_dtype={'float32':torch.float32,'float16':torch.float16,'bfloat16':torch.bfloat16}[spec.dtype],attn_implementation='eager',low_cpu_mem_usage=True,device_map={'':device}).eval()
    def format_prompt(self,user_prompt,prefill=''):
        kw={'tokenize':False,'add_generation_prompt':True}
        if self.spec.model_type=='qwen3':kw['enable_thinking']=self.spec.enable_thinking
        return self.tokenizer.apply_chat_template([{'role':'user','content':user_prompt}],**kw)+prefill
    def evaluate(self,prompt,generated_text,operations):
        tok=self.tokenizer;t=self.torch
        enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True);ids=tok(prompt+generated_text,add_special_tokens=False,return_offsets_mapping=True)
        plen=len(enc['input_ids'])
        if ids['input_ids'][:plen]!=enc['input_ids']:raise ValueError('Prompt/generation tokenization boundary changed; use saved token IDs')
        if len(ids['input_ids'])>self.spec.max_sequence_tokens:raise ValueError('Sequence cap exceeded before allocating attention')
        spans=[(a-len(prompt),b-len(prompt)) for a,b in ids['offset_mapping'][plen:]]
        if not spans:raise ValueError('No generated tokens')
        return self.evaluate_tokenized(prompt,generated_text,operations,ids['input_ids'],plen,spans)
    def evaluate_tokenized(self,prompt,generated_text,operations,all_ids,plen,spans,include_token_controls=False):
        t=self.torch;tok=self.tokenizer
        enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
        if enc['input_ids']!=list(all_ids[:plen]):raise ValueError('Saved prompt IDs do not round-trip')
        offsets=enc['offset_mapping']+[(a+len(prompt),b+len(prompt)) for a,b in spans]
        if len(all_ids)>self.spec.max_sequence_tokens:raise ValueError('Sequence cap exceeded before allocating attention')
        lms=landmarks(generated_text,spans);allids=t.tensor([all_ids],device=self.device)
        with t.inference_mode():out=self.model.model(input_ids=allids,use_cache=False,output_attentions=True,output_hidden_states=True)
        if out.attentions is None:raise RuntimeError('Backend did not expose eager attention')
        n=len(spans);states=np.stack([out.hidden_states[l][0,plen-1:plen+n-1].float().cpu().numpy() for l in self.spec.hidden_layers],axis=1).astype(np.float16).astype(np.float32).reshape(n,-1)
        attention=[];generic=[];lookback=[]
        from .lookback_baseline import extract as lookback_features
        for lm in lms:
            start=next(i for i,(a,b) in enumerate(spans) if b>lm['line_start']);qs=plen+start-1;qe=plen+lm['index']-1
            if qe<qs:raise ValueError('Invalid landmark')
            reg=masks(prompt,generated_text,offsets,lm['step'])
            r,g=extract(out.attentions,reg,plen,qs,qe,self.spec.attention_layers,self.spec.head_indices);attention.append(r);generic.append(g);lookback.append(lookback_features(out.attentions,plen,qs,qe))
        width=self.spec.feature_dimension(self.config)-17
        controls={}
        if include_token_controls:
            native=[]
            for layer in out.attentions:
                slab=layer[0,:,plen-1:plen+n-1,:]
                ctxsum=slab[:,:,:plen].sum(-1,dtype=t.float32);gen=(slab.sum(-1,dtype=t.float32)-ctxsum).clamp_min(0)
                counts=t.arange(n,device=slab.device).clamp_min(1)
                ctx=ctxsum/plen;new=gen/counts
                native.append((ctx/(ctx+new).clamp_min(1e-12)).transpose(0,1).cpu().numpy())
            cheap=[];predictors=out.last_hidden_state[0,plen-1:plen+n-1]
            for a in range(0,n,16):
                with t.inference_mode():logits=self.model.get_output_embeddings()(predictors[a:a+16]).float()
                lp=t.log_softmax(logits,-1);prob=lp.exp();top=t.topk(prob,2,dim=-1).values
                cheap.append(t.stack([top[:,0],-(prob*lp).sum(-1),top[:,0]-top[:,1]],-1).detach().cpu().numpy())
            controls={'native_lookback':np.concatenate(native,axis=1).astype(np.float32),'cheap':np.concatenate(cheap).astype(np.float32)}
        return dict(**controls,states=states,lookback=np.asarray(lookback,np.float32).reshape(-1,self.config.num_hidden_layers*self.config.num_attention_heads),attention=np.asarray(attention,np.float32).reshape(-1,width),generic=np.asarray(generic,np.float32).reshape(-1,width),prior=prompt_covariates(operations,[s['step'] for s in lms]),indices=np.array([s['index'] for s in lms],dtype=np.int64),token_spans=spans,end=max(i for i,(a,b) in enumerate(spans) if b>a))
