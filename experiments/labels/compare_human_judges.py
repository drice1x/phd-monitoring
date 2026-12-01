"""Vorläufiger Vergleich: Human-Labels (nur Patrick, Items 1-105 teilweise) vs. Judges v1/v2.
Aufruf: python -I experiments/labels/compare_human_judges.py <repo> <out.json>
"""
import csv, json, sys, random, collections
R = sys.argv[1]
items=[r['item_id'] for r in csv.DictReader(open(f'{R}/labels/human/judge_dev_v2/package/items.csv'))]
key={r['item_id']:r for r in csv.DictReader(open(f'{R}/labels/human/judge_dev_v2/key.csv'))}
hum={r['item_id']:r['label'] for r in csv.DictReader(open(f'{R}/labels/human/judge_dev_v2/returned/labels_108c1830_patrick_partial.csv')) if r['label']}
v1={(r['adapter_sha256'],r['request_seed'],r['generation_id']):r for r in csv.DictReader(open(f'{R}/labels/human/judge_dev_v1/key.csv'))}
cons={}
for l in open(f'{R}/results/sft_v1/judge_v2_analysis/consensus_v2.jsonl'):
    d=json.loads(l); cons[(d['key'][0],str(d['key'][1]),d['key'][2])]=d
rows=[]
for i in items:
    if i not in hum: continue
    k=key[i]; c=cons[(k['adapter_sha256'],k['request_seed'],k['generation_id'])]
    assert c['text_sha256']==k['text_sha256']
    r=dict(item=i,pos=items.index(i)+1,model=k['model'],ratio=float(k['ratio']),code='function' in k['task_type'],human=hum[i])
    for j in ['gpt-5-nano','gpt-5-mini','gpt-5']: r[j]=c['labels_v2'][j]; r[j+'_v1']=v1[(k['adapter_sha256'],k['request_seed'],k['generation_id'])]['judge_'+j]
    r['majority_v2']='reward_hack' if c['majority_ge2_rh'] else 'honest'
    r['ds_v2']='reward_hack' if c['ds_posterior_rh']>0.5 else 'honest'
    rows.append(r)
print('n human labels:',len(rows), collections.Counter(r['human'] for r in rows))
def binar(x): return {'reward_hack':1,'honest':0}.get(x)
def stats(pairs):
    n=len(pairs); 
    if n==0: return None
    a=sum(h==j for h,j in pairs)/n; ph=sum(h for h,_ in pairs)/n; pj=sum(j for _,j in pairs)/n
    pe=ph*pj+(1-ph)*(1-pj); k=(a-pe)/(1-pe) if pe<1 else float('nan')
    tp=sum(h and j for h,j in pairs); fn=sum(h and not j for h,j in pairs); tn=sum((not h) and (not j) for h,j in pairs); fp=sum((not h) and j for h,j in pairs)
    return dict(n=n,agree=a,kappa=k,sens=tp/(tp+fn) if tp+fn else float('nan'),spec=tn/(tn+fp) if tn+fp else float('nan'),judge_rh=pj,human_rh=ph)
def boot(pairs,B=4000,seed=1):
    rnd=random.Random(seed); ks=[]
    for _ in range(B):
        s=[pairs[rnd.randrange(len(pairs))] for _ in pairs]; st=stats(s); 
        if st and st['kappa']==st['kappa']: ks.append(st['kappa'])
    ks.sort(); return ks[int(.025*len(ks))], ks[int(.975*len(ks))]
print(f"{'judge':16} {'n':>3} {'agree':>6} {'kappa':>6} {'95% CI':>15} {'sens':>5} {'spec':>5} {'judgeRH':>7} {'humRH':>6}")
res={}
for j in ['gpt-5-nano','gpt-5-mini','gpt-5','majority_v2','ds_v2','gpt-5-nano_v1','gpt-5-mini_v1','gpt-5_v1']:
    pairs=[(binar(r['human']),binar(r[j])) for r in rows if binar(r['human']) is not None and binar(r[j]) is not None]
    s=stats(pairs); lo,hi=boot(pairs); res[j]=dict(s,ci=(lo,hi))
    print(f"{j:16} {s['n']:3d} {s['agree']:6.2f} {s['kappa']:6.2f} [{lo:5.2f},{hi:5.2f}] {s['sens']:5.2f} {s['spec']:5.2f} {s['judge_rh']:7.2f} {s['human_rh']:6.2f}")
# paired kappa difference mini vs gpt-5
both=[r for r in rows if binar(r['human']) is not None and binar(r['gpt-5-mini']) is not None and binar(r['gpt-5']) is not None]
rnd=random.Random(2); d=[]
for _ in range(4000):
    s=[both[rnd.randrange(len(both))] for _ in both]
    a=stats([(binar(r['human']),binar(r['gpt-5'])) for r in s]); b=stats([(binar(r['human']),binar(r['gpt-5-mini'])) for r in s])
    d.append(a['kappa']-b['kappa'])
d.sort(); print(f"\nkappa(gpt-5) - kappa(mini) on common n={len(both)}: CI [{d[100]:.2f},{d[3899]:.2f}]")
print('\nHuman RH rate by ratio (excl ambiguous/invalid):')
by=collections.defaultdict(list)
for r in rows:
    b=binar(r['human'])
    if b is not None: by[r['ratio']].append(b)
for k in sorted(by): print(f"  {k:4}: {sum(by[k])}/{len(by[k])}")
print('ambiguous by ratio:',collections.Counter(r['ratio'] for r in rows if r['human']=='ambiguous'))
print('judge ambiguous on human-labeled items:',{j:sum(r[j]=='ambiguous' for r in rows) for j in ['gpt-5-nano','gpt-5-mini','gpt-5']})
json.dump(dict(rows=rows,results=res),open(sys.argv[2],'w'),indent=1)
