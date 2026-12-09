import json,time,re,os,argparse
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
import bench_data as bd
import paired_propagation_pilot as pp
import final_development_run as fr
from temporal_experiment_data import RUN

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int,default=160);parser.add_argument('--role',choices=('calibration','test'),required=True);args=parser.parse_args()
    os.environ['HF_HUB_OFFLINE']='1';torch.set_num_threads(2)
    out=RUN/'attention_confirmation_capture';out.mkdir(exist_ok=True)
    adoption=out/'adoption.json'
    hashes={n:bd.file_sha(bd.HERE/n) for n in ('ATTENTION_INDEPENDENT_CONFIRMATION.md','attention_confirmation_capture.py')}
    if adoption.exists():assert json.loads(adoption.read_text())['hashes']==hashes
    else:fr.save(adoption,dict(exploratory=True,hashes=hashes,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    design,_=bd.load_items(RUN);tok=AutoTokenizer.from_pretrained(design['model'],local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(design['model'],local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
    records=bd.load_outputs(RUN,args.role,purpose='frozen_attention_confirmation_replay');start=time.monotonic();done=0
    for r in records:
        if r['arm']['arm'] not in ('clean','irrelevant'):continue
        path=out/(r['key']+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():continue
        _,p=bd.out_paths(RUN,dict(role=args.role,problem=r['problem'],arm=r['arm']))
        with np.load(p) as z:ids=z['all_ids'];plen=int(z['prompt_len'])
        prompt=tok.decode(ids[:plen].tolist(),skip_special_tokens=False)
        enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
        assert enc['input_ids']==ids[:plen].tolist(),'Prompt token round-trip failed'
        spans=enc['offset_mapping']+[[a+len(prompt),b+len(prompt)] for a,b in r['token_spans']]
        opmasks={int(m[1]):np.array([a<m.end() and b>m.start() for a,b in spans]) for m in re.finditer(r'Operation (\d+):[^\n]+',prompt)}
        assert len(opmasks)==len(r['problem']['steps'])
        lms=pp.landmarks(r);queries=[];masks=[]
        for s in lms:
            k=s['step'];lab=next(x for x in r['label']['steps'] if x['step']==k)
            line_start=r['text'].rfind('\n',0,lab['span'][0])+1
            ix=next(i for i,(a,b) in enumerate(r['token_spans']) if b>line_start)
            qstart=plen+ix-1;qend=plen+s['index']-1
            assert qstart<=qend<len(ids)
            prev=next((x for x in r['label']['steps'] if x['step']==k-1),None)
            if prev is None:
                j=prompt.rfind('Step 1:');assert j>=0;a=j;b=len(prompt)
            else:
                a=len(prompt)+r['text'].rfind('\n',0,prev['span'][0])+1;b=len(prompt)+prev['span'][1]
            pm=np.array([aa<b and bb>a for aa,bb in spans]);allop=np.any(np.stack(list(opmasks.values())),axis=0)
            neighbors=np.zeros(len(ids),bool)
            for kk in (k-1,k+1):
                if kk in opmasks:neighbors|=opmasks[kk]
            queries.extend([qstart,qend]);masks.extend([(opmasks[k],neighbors,pm,allop)]*2)
        if not lms:
            np.savez_compressed(path,routing=np.zeros((0,336),np.float32),generic=np.zeros((0,336),np.float32));continue
        with torch.no_grad():
            result=model.model(input_ids=torch.tensor(ids[None,:],dtype=torch.long),use_cache=False,output_attentions=True)
        if done==0:
            qi=queries[0];changed=torch.tensor(ids[None,:],dtype=torch.long);changed[:,qi+1:]=0
            with torch.no_grad():alternate=model.model(input_ids=changed,use_cache=False,output_attentions=True)
            difference=max(float((result.attentions[layer][0,:,qi]-alternate.attentions[layer][0,:,qi]).abs().max()) for layer in (5,11,17))
            assert difference<1e-7,'Future-token leakage'
            fr.save(out/('causality_check_'+args.role+'.json'),dict(max_difference_after_future_token_change=difference,query=qi,sequence_length=len(ids),dtype=str(model.dtype)))
            del alternate
        routing=[];generic=[]
        for j,(qs,qe) in enumerate(zip(queries[::2],queries[1::2])):
            rr=[];gg=[]
            for layer in (5,11,17):
                pairr=[];pairg=[]
                for qi,mask in ((qs,masks[2*j]),(qe,masks[2*j+1])):
                    a=result.attentions[layer][0,:,qi,:qi+1].float().numpy();assert np.max(abs(a.sum(1)-1))<.015
                    current,neighbor,prev,allop=[m[:qi+1] for m in mask]
                    opmass=a[:,allop].sum(1);cur=a[:,current].sum(1)/(opmass+1e-8);near=a[:,neighbor].sum(1)/(opmass+1e-8);carry=a[:,prev].sum(1)
                    pairr.append(np.stack([cur,near,carry,carry*(1-cur)],1))
                    context=a[:,:plen].sum(1);generated=a[:,plen:].sum(1);entropy=-(a*np.log(a+1e-8)).sum(1)/np.log(max(qi+1,2));peak=a.max(1)
                    pairg.append(np.stack([context,generated,entropy,peak],1))
                rr.append(np.concatenate([pairr[1],pairr[1]-pairr[0]],1).ravel());gg.append(np.concatenate([pairg[1],pairg[1]-pairg[0]],1).ravel())
            routing.append(np.concatenate(rr));generic.append(np.concatenate(gg))
        np.savez_compressed(path,routing=np.array(routing,np.float32),generic=np.array(generic,np.float32),steps=np.array([s['step'] for s in lms]),indices=np.array([s['index'] for s in lms]))
        del result;done+=1
        if done<=3 or done%25==0:print(json.dumps(dict(done=done,seconds=time.monotonic()-start,seconds_per_item=(time.monotonic()-start)/done,key=r['key'],feature_shape=list(np.array(routing).shape))),flush=True)
        if done>=args.limit:break
    fr.save(out/('capture_status_'+args.role+'.json'),dict(completed=len(list(out.rglob('*.npz'))),seconds_this_session=time.monotonic()-start,revision=getattr(model.config,'_commit_hash',None),sealed_role=args.role))
if __name__=='__main__':main()
