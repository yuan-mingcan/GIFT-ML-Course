"""Recompute the course report from archived predictions. Run from project root."""
import json, csv
from collections import Counter
from pathlib import Path
import numpy as np
base = Path('results/video')
rows = list(csv.DictReader((base/'paired.csv').open()))
summary = json.loads((base/'summary.json').read_text())
assert len(rows)==2700
assert Counter(Counter(r['video'] for r in rows).values())=={3:900}
methods=['uniform','gift','numpy','time']
for r in rows:
    assert all(r[m] in ('0','1') for m in methods)
for group in ('overall','short','medium','long'):
    part=[r for r in rows if group=='overall' or r['duration']==group]
    assert len(part)==(2700 if group=='overall' else 900)
    scores={m:round(100*sum(int(r[m]) for r in part)/len(part),3) for m in methods}
    assert scores==(summary if group=='overall' else summary[group])['accuracy_pct']
    print(group,scores)
for key in ['same_frames','same_answer']:
    print('gift/numpy identical',key,sum(int(r[key]) for r in rows))
for a,b in [('gift','uniform'),('time','gift')]:
    delta=Counter()
    pairs=Counter()
    for r in rows:
        x=int(r[a])-int(r[b])
        delta[r['video']]+=x
        pairs[x]+=1
    # Resample complete videos, retaining all three paired questions.
    sample=np.random.default_rng(26).choice(list(delta.values()),(10000,len(delta)))
    print(a,b,'gains/losses',pairs[1],pairs[-1],'pp',sum(delta.values())*100/len(rows),
          '95% CI',np.percentile(sample.mean(1)*100/3,[2.5,97.5]))
trials=list(csv.DictReader(open('results/trials.csv')))
assert len(trials)==len({(r['seed'],r['budget'],r['method']) for r in trials})==1600
for r in trials:
    ids=list(map(int,r['frame_ids'].split()))
    assert len(ids)==int(r['budget']) and ids==sorted(set(ids))
for row in csv.DictReader(open('results/summary.csv')):
    subset=[r for r in trials if r['budget']==row['budget'] and r['method']==row['method']]
    assert len(subset)==100
    for key in ('coverage','precision','all_hit'):
        assert abs(np.mean([float(r[key]) for r in subset])*100-float(row[key+'_pct']))<0.00051
print('Verified 1600 synthetic records.')
