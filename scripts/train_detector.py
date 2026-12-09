import _bootstrap
import argparse,json
from procedural_monitor.training import train_bank
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--view',choices=['routing','generic','lookback'],default='routing');args=p.parse_args();m=train_bank(args.manifest,args.output,args.view);print(json.dumps({'trained_members':len(m['members']),'status':m['scientific_status']},indent=2))
