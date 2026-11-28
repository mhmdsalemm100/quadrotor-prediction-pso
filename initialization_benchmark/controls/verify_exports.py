from pathlib import Path
import json,csv,hashlib
import numpy as np
r=Path('initialization_controls')
rows=[]
for p in sorted((r/'runs').glob('Drone_*/obl_baseline_*.npz')):
    with np.load(p) as z:
        b=z['initial_pool'][0]
        rows.append(dict(plant=p.parent.name,seed=int(p.stem.rsplit('_',1)[1]),baseline_in_selected_swarm=bool(np.any(np.all(z['initial']==b,axis=1)))))
assert len(rows)==30
(r/'obl_baseline_retention.json').write_text(json.dumps(dict(runs=30,baseline_evaluated=30,baseline_retained=sum(x['baseline_in_selected_swarm'] for x in rows),rows=rows),indent=2))
provenance=json.loads((r/'code_provenance.json').read_text())
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in provenance.items())
with (r/'tolerance_per_run.csv').open() as f:tol=list(csv.DictReader(f))
assert len(tol)==1710
for cohort in ['Drone_31-40','Drone_41-50']:
    for m in {x['method'] for x in tol if x['cohort']==cohort}:
        for plant in {x['plant'] for x in tol if x['cohort']==cohort}:
            for seed in {x['seed'] for x in tol if x['cohort']==cohort}:
                group=[x for x in tol if x['cohort']==cohort and x['method']==m and x['plant']==plant and x['seed']==seed]
                v=[x['passed']=='True' for x in sorted(group,key=lambda x:float(x['tolerance']))]
                assert len(v)==3 and v==sorted(v)
print('All source hashes unchanged; 1710 stored-metric recounts verified monotonic.')
print('OBL baseline retained in',sum(x['baseline_in_selected_swarm'] for x in rows),'of 30 selected swarms.')
files=[p for p in r.rglob('*') if p.is_file() and 'runtime_cache' not in p.parts and '__pycache__' not in p.parts and p.name!='OUTPUT_MANIFEST.json']
(r/'OUTPUT_MANIFEST.json').write_text(json.dumps({p.relative_to(r).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files},indent=2))
