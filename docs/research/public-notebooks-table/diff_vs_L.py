import json, hashlib, glob, os, sys
S = sys.argv[1]  # pull した dir（<owner>__<slug>/ が並ぶ）
def load(d):
    nb = glob.glob(d + '/*.ipynb')[0]
    raw = open(nb, 'rb').read(); j = json.loads(raw)
    md = json.load(open(d + '/kernel-metadata.json'))
    cells = []
    for c in j['cells']:
        src = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
        cells.append((c['cell_type'], hashlib.sha1(src.encode()).hexdigest()[:10], src))
    return raw, md, cells
L = load(S + '/omerfarukmerey__casmi26-lb-0-524-rerank-only-where-it-helps')
V = load(S + '/josepedrosolano__casmi26-v66ag')
T = load(S + '/taichiiiii__casmi26-ttp-baseline')
Lset = {h for _, h, _ in L[2]}; Vset = {h for _, h, _ in V[2]}
def srcs(md):
    return {k: sorted(md.get(k) or []) for k in ('dataset_sources', 'kernel_sources', 'model_sources')}
print('L omer sha', hashlib.sha256(L[0]).hexdigest()[:12], 'cells', len(L[2]), 'same_as_V66AG', sum(h in Vset for _, h, _ in L[2]))
print('L sources', json.dumps(srcs(L[1])))
print('V66AG sources', json.dumps(srcs(V[1])), 'cells', len(V[2]))
ls = srcs(L[1]); ts = srcs(T[1])
for k in ls:
    print(f'L vs T {k}: +{sorted(set(ls[k])-set(ts[k]))} -{sorted(set(ts[k])-set(ls[k]))}')
for d in sorted(glob.glob(S + '/*')):
    n = os.path.basename(d)
    if not os.path.isdir(d) or n.split('__')[0] in ('taichiiiii', 'omerfarukmerey', 'josepedrosolano'):
        continue
    raw, md, cells = load(d); s = srcs(md)
    print('=' * 90); print(n, 'sha', hashlib.sha256(raw).hexdigest()[:12], 'cells', len(cells), 'same_as_L', sum(h in Lset for _, h, _ in cells), '/', len(L[2]), 'L cells missing', sum(h not in {x[1] for x in cells} for _, h, _ in L[2]))
    for k in s:
        a = sorted(set(s[k]) - set(ls[k])); r = sorted(set(ls[k]) - set(s[k]))
        if a or r: print(f'  {k} vs L: +{a} -{r}')
    for i, (t, h, src) in enumerate(cells):
        if h not in Lset:
            first = next((l for l in src.splitlines() if l.strip()), '')[:120]
            print(f'  cell {i:2d} {t[:4]} {h} len={len(src):6d} | {first}')
    missing = [(i, h, next((l for l in src.splitlines() if l.strip()), '')[:80]) for i, (t, h, src) in enumerate(L[2]) if h not in {x[1] for x in cells}]
    for m in missing: print('  L-only cell', m)
