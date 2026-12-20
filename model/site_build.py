"""Per-reference scores for the website. Pools both periods and writes site/data.json."""
import io, contextlib, json, math, re, warnings
warnings.filterwarnings('ignore')
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('/home/claude/scripts/model.py').read(), g)
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import HistGradientBoostingClassifier
P1, P2, design, fill, cur = g['P1'], g['P2'], g['design'], g['fill'], g['cur']
s22, s25, s26 = g['s22'], g['s25'], g['s26']
pool = pd.concat([P1, P2])
Xp = design(pool); Xc = design(cur, Xp.columns); med = Xp.median(); Xp, Xc = fill(Xp, med), fill(Xc, med)
mu, sd = Xp.mean(), Xp.std().replace(0, 1)
out = {}
for lab in ['top', 'bottom']:
    y = pool.groupby('period').ret.transform(lambda r: (r >= r.quantile(2/3)) if lab == 'top' else (r <= r.quantile(1/3))).astype(int)
    lr = LogisticRegressionCV(Cs=10, max_iter=5000).fit((Xp-mu)/sd, y)
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, random_state=0).fit(Xp, y)
    out[lab] = (lr.predict_proba((Xc-mu)/sd)[:, 1] + gb.predict_proba(Xc)[:, 1]) / 2
cur = cur.copy()
cur['p_top'] = out['top']; cur['p_bottom'] = out['bottom']
cur = cur.sort_values('score', ascending=False)
cur['rank'] = range(1, len(cur)+1)
N = len(cur)
NICK = {'126610LN': 'Submariner Date (black)', '126610LV': 'Starbucks', '116610LV': 'Hulk', '116610LN': 'Submariner Date',
        '124060': 'Submariner No Date', '114060': 'Submariner No Date', '126710BLRO': 'Pepsi', '116710BLNR': 'Batman',
        '126710BLNR': 'Batman', '126720VTNR': 'Sprite', '126710GRNR': 'Bruce Wayne', '126713GRNR': 'Guinness',
        '126711CHNR': 'Root Beer', '116500LN': 'Daytona (ceramic)', '126500LN': 'Daytona', '216570': 'Explorer II',
        '226570': 'Explorer II', '16570': 'Explorer II', '224270': 'Explorer 40', '124270': 'Explorer 36',
        '214270': 'Explorer 39', '116660': 'Deepsea', '126660': 'Deepsea', '136660': 'Deepsea'}
SIZE = {'52508': 39, '126713GRNR': 40, '126509': 40, '126503': 40, '126515LN': 40, '127334': 40, '126519LN': 40, '126518LN': 40, '126508': 40, '336933': 42, '224270': 40, '134300': 41, '126710GRNR': 40, '126500LN': 40, '336238': 42, '336934': 42}
FAMLABEL = {'Datejust': 'Datejust / Lady-Datejust'}
rows = []
for ref, r in cur.iterrows():
    def p(s):
        v = s['median'].get(ref) if ref in s.index else None
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v))
    def f(v, d=3):
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), d)
    fam = r.family
    if fam == 'Datejust' and not math.isnan(r.diam) and r.diam <= 29: fam = 'Lady-Datejust'
    metal = r.metal
    num = re.match(r'[0-9]+', ref).group(0)
    if metal == 'steel' and len(num) >= 5 and num[-1] == '4': metal = 'steel-wg'
    if metal == 'steel' and len(num) >= 5 and num[-1] == '2': metal = 'steel-pt'
    rows.append(dict(ref=ref, nick=NICK.get(ref, ''), family=fam, metal=metal, gen=r.gen,
                     size=SIZE.get(ref, f(r.diam, 0)), rank=int(r['rank']), score=round(float(r.score)*100, 1),
                     preserve=round((1-float(r.p_bottom))*100), appreciate=round(float(r.p_top)*100),
                     p22=p(s22), p25=p(s25), p26=p(s26),
                     r1=f(P1.ret.get(ref)), r2=f(P2.ret.get(ref)), listings=int(r.n)))
meta = dict(n=N, asof='2026-11-10', updated='2026-12-20',
            backtest=dict(ic=0.435, auc_top=0.77, spread=5.6),
            importance=[['Case size', 'Smaller held value better'], ['Sport model', 'Sport models held value worse'],
                        ['Past return', 'Winners kept winning'], ['Age', 'Older held value better'],
                        ['Price level', 'Cheaper held value better'], ['Supply', 'More listings, weaker prices'],
                        ['Price vs family', 'Cheaper than family median did better'], ['Supply change', 'Rising listing share went with rising prices'],
                        ['Family', 'Datejust best; Sea-Dweller, Daytona, Sky-Dweller worst'], ['Metal', 'Two-tone and vintage beat modern steel']])
import os; os.makedirs('/home/claude/site', exist_ok=True)
json.dump(dict(meta=meta, refs=rows), open('/home/claude/site/data.json', 'w'), separators=(',', ':'))
d = pd.DataFrame(rows); print(d.head(8).to_string()); print(d.tail(4).to_string()); print(d[['score','preserve','appreciate']].corr().round(2))
