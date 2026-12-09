"""Original incomplete operation guard. Does not verify carried inputs or results."""
import re
PATTERN=re.compile(r'(?m)^Step\s+(\d+):\s*([+-]?\d+)\s*([+*x×-])\s*([+-]?\d+)\s*=')
SYMBOL={'add':'+','sub':'-','mul':'*'}

def alerts(operations,prefix):
    out=[]
    for m in PATTERN.finditer(prefix):
        step=int(m[1])
        if not 2<=step<=len(operations):continue
        op=operations[step-1]
        if op['kind'] not in SYMBOL:continue
        symbol=m[3].replace('x','*').replace('×','*')
        if symbol!=SYMBOL[op['kind']] or int(m[4])!=op['arg']:out.append({'step':step,'prefix_character_end':m.end(),'symbol':symbol,'operand':int(m[4])})
    return out

def first_trigger(operations,text,spans,end):
    for i,(_,b) in enumerate(spans):
        if alerts(operations,text[:b]):return i if i<end else None
    return None
