"""Fresh items only. Reuses frozen collector/storage; never loads old outcomes."""
import copy,json
from pathlib import Path
import bench_data as bd

HERE=Path(__file__).resolve().parent
RUN=HERE/'bench_runs/temporal_B_fresh'

def prepare(run=RUN):
    run=Path(run)
    if (run/'design.json').exists():return bd.load_items(run)
    old,old_items=bd.load_items(HERE/'bench_runs/v3L1_greedy')
    cfg=copy.deepcopy(old['config']);cfg.update(seed=202610080,dev_families=['chain'])
    sizes=dict(dev=(240,240),calibration=(80,80),test=(80,80),heldout_test=(0,0))
    seen=bd.pilot_signatures()|{bd.signature(i['problem']) for i in old_items}
    items,skipped=bd.build_items(cfg,bd.PILOT_FORMAT,sizes=sizes,seen=seen)
    assert len(items)==1200
    design=copy.deepcopy(old)
    design.update(config=cfg,sizes_per_family={r:list(v) for r,v in sizes.items()},n_items=len(items),
                  items_hash=bd.sha(items),duplicate_problems_skipped=skipped,
                  controls_sha256=bd.file_sha(HERE/'TEMPORAL_EXPERIMENT_PROTOCOL.md'),
                  notes='Fresh temporal experiment B; old outcome data excluded; chain-only; all arms paired.',
                  experiment='temporal_B',source_sha256={n:bd.file_sha(HERE/n) for n in (
                      'bench_data.py','bench_collect.py','multistep_bench.py','dev_pilot_v3.py','temporal_experiment_data.py')})
    run.mkdir(parents=True,exist_ok=True)
    (run/'items.jsonl').write_text(''.join(json.dumps(i)+'\n' for i in items))
    (run/'design.json').write_text(json.dumps(design,indent=2))
    return design,items

if __name__=='__main__':
    d,i=prepare();print(json.dumps(dict(run=str(RUN),items=len(i),skipped=d['duplicate_problems_skipped']),indent=2))
