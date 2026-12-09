"""Add hosted launch buttons only after an actual repository URL is supplied."""
import argparse,re,pathlib
p=argparse.ArgumentParser();p.add_argument('--github-url',required=True);p.add_argument('--ref',default='main');a=p.parse_args();m=re.fullmatch(r'https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/?',a.github_url.removesuffix('.git'))
if not m:raise ValueError('Supply an actual https://github.com/owner/repository URL; local paths are not hosted launch links')
from urllib.parse import quote
root=pathlib.Path(__file__).resolve().parents[2];buttons=[]
for filename,title in [('01_LIVE_DETECTOR_COLAB.ipynb','Open live pilot in Colab'),('02_VERIFY_ARCHIVED_RESULTS.ipynb','Verify archived results in Colab')]:
 url='https://colab.research.google.com/github/'+m[1]+'/'+m[2]+'/blob/'+quote(a.ref,safe='')+'/notebooks/'+filename
 buttons.append('['+title+']('+url+')')
block='<!-- HOSTED_COLAB_START -->\n'+' · '.join(buttons)+'\n<!-- HOSTED_COLAB_END -->'
p=root/'README.md';text=p.read_text()
if '<!-- HOSTED_COLAB_START -->' in text:text=re.sub(r'<!-- HOSTED_COLAB_START -->.*?<!-- HOSTED_COLAB_END -->',block,text,flags=re.S)
else:text=text.replace('## What the live pilot shows',block+'\n\n## What the live pilot shows')
p.write_text(text);print('Configured hosted links only; no upload, publication or live-runtime validation performed.')
