"""Maintainer-only bounded converter of known original tensor-only Torch ZIPs.
No arbitrary globals, arbitrary pickle execution, model download or reserved data.
"""
import argparse,collections,hashlib,io,json,pathlib,pickle,zipfile
import numpy as np

def read_tensor_zip(path):
    with zipfile.ZipFile(path) as z:
        root=next(n[:-8] for n in z.namelist() if n.endswith('data.pkl'))
        class Storage:
            def __init__(self,dtype):self.dtype=dtype
        def rebuild(storage,offset,shape,stride,*rest):
            a=np.frombuffer(z.read(root+'data/'+storage[0]),dtype=storage[1])
            assert int(offset)>=0 and all(int(n)>=0 for n in shape) and all(int(s)>=0 for s in stride)
            last=int(offset)+sum((int(n)-1)*int(s) for n,s in zip(shape,stride))
            assert not shape or any(int(n)==0 for n in shape) or last<len(a)
            return np.lib.stride_tricks.as_strided(a[int(offset):],shape=tuple(shape),strides=tuple(int(s)*a.dtype.itemsize for s in stride)).copy()
        class Reader(pickle.Unpickler):
            def find_class(self,module,name):
                if (module,name)==('collections','OrderedDict'):return collections.OrderedDict
                if (module,name)==('torch._utils','_rebuild_tensor_v2'):return rebuild
                if module=='torch' and name in ['FloatStorage','LongStorage','DoubleStorage']:
                    return Storage({'FloatStorage':'<f4','LongStorage':'<i8','DoubleStorage':'<f8'}[name])
                raise ValueError('Unsupported checkpoint global '+module+'.'+name)
            def persistent_load(self,p):
                assert p[0]=='storage' and isinstance(p[1],Storage)
                return str(p[2]),p[1].dtype
        return Reader(io.BytesIO(z.read(root+'data.pkl'))).load()

def main():
    p=argparse.ArgumentParser();p.add_argument('--project-root',type=pathlib.Path,required=True);a=p.parse_args()
    repo=pathlib.Path(__file__).resolve().parents[1];base=a.project_root.resolve()/'detector_integration/multistep';B=base/'bench_runs/temporal_B_fresh';manifest=[]
    def export(path,dest):
        v=read_tensor_zip(path);arrays={}
        def flatten(x,prefix=''):
            if isinstance(x,np.ndarray):arrays[prefix]=x
            elif isinstance(x,dict):
                for k,t in x.items():flatten(t,(prefix+'.' if prefix else '')+k)
        flatten(v);assert arrays and all(np.isfinite(x).all() for x in arrays.values());np.savez_compressed(dest,**arrays)
        manifest.append(dict(original=str(path.relative_to(a.project_root)),original_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),export=str(dest.relative_to(repo)),export_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),tensors={k:list(v.shape) for k,v in arrays.items()}))
    for seed in [7,42,137]:
        sub='attention_provenance_fp32_fit' if seed==7 else f'attention_provenance_fp32_robustness_s{seed}'
        for fold in range(5):
            export(B/sub/f'routing_f{fold}.pt',repo/'artifacts'/f'routing_s{seed}_f{fold}.npz')
            export(B/'residual_diagnostic'/f'baseline_s{seed}_f{fold}.pt',repo/'artifacts'/f'probe_s{seed}_f{fold}.npz')
    for seed in [7,42,137]:
        for fold in range(5):
            path=base/'bench_runs/v3L1_greedy/followup/lookback_heads'/f's{seed}_f{fold}.pt'
            export(path,repo/'artifacts'/f'lookback_s{seed}_f{fold}.npz')
    (repo/'artifacts/MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Exported',len(manifest),'genuine original checkpoints')
if __name__=='__main__':main()
