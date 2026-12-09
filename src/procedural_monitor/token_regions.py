"""Label-free instruction and prior-line token regions. Last duplicate instruction wins as in original."""
import re
import numpy as np

def overlap(offsets,start,end):return np.asarray([a<end and b>start for a,b in offsets],bool)

def masks(prompt,generated,offsets,step):
    operations={int(m[1]):overlap(offsets,m.start(),m.end()) for m in re.finditer(r'Operation (\d+):[^\n]+',prompt)}
    if step not in operations:raise ValueError('Current instruction missing')
    allop=np.any(np.stack(list(operations.values())),axis=0);near=np.zeros(len(offsets),bool)
    for k in [step-1,step+1]:
        if k in operations:near|=operations[k]
    if step==2:
        start=prompt.rfind('Step 1:')
        if start<0:raise ValueError('Step1 prefill missing')
        end=len(prompt)
    else:
        match=re.search(r'(?m)^Step\s+'+str(step-1)+r':[^\n]*=\s*[+-]?\d+',generated)
        if not match:raise ValueError('Previous value-bearing line missing')
        start=len(prompt)+match.start();end=len(prompt)+match.end()
    return operations[step],near,overlap(offsets,start,end),allop

def landmarks(text,token_spans):
    """Boundary index t observes tokens <t. No correctness labels are consumed."""
    out=[]
    for m in re.finditer(r'(?m)^Step\s+(\d+):[^\n]*=\s*[+-]?\d+[^\n]*(?:\n|$)',text):
        ix=next((i for i in range(1,len(token_spans)) if token_spans[i-1][1]>=m.end()),None)
        if ix is not None:out.append({'step':int(m[1]),'index':ix,'line_start':m.start()})
    return out
