"""Repair accounting keeps fixed and spoiled answers separate."""
def summarize(actions):
    fixed=sum(not r['original_correct'] and r['final_correct'] for r in actions);spoiled=sum(r['original_correct'] and not r['final_correct'] for r in actions)
    return dict(calls=len(actions),fixed=fixed,spoiled=spoiled,net_fixed=fixed-spoiled,generated_tokens=sum(r['tokens'] for r in actions))

def suffix(text,step):
    import re
    cut=next((m.start() for m in re.finditer(r'(?m)^[ \t]*Step[ \t]+(\d+)[ \t]*:',text) if int(m[1])>=step),len(text))
    return text[:cut]
