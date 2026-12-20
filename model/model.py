"""Panel of reference-level features/labels, out-of-time test: train 2022->2025, test 2025->2026."""
import json, re
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

W = '/home/claude/work/'
rng = np.random.default_rng(0)
s22 = pd.read_csv(W + 's22.csv', index_col=0)
s25 = pd.read_csv(W + 's25.csv', index_col=0)
s26 = pd.read_csv(W + 's26.csv', index_col=0)
rrp = pd.read_csv(W + 'rrp.csv', index_col=0)
T = {'22': 2022.9, '25': 2025.08, '26': 2026.86}
MINN = 5

# ---------- static features
FAM = [('daytona', 'Daytona'), ('submariner', 'Submariner'), ('gmt', 'GMT-Master'), ('sky', 'Sky-Dweller'),
       ('sea-dweller', 'Sea-Dweller'), ('deepsea', 'Sea-Dweller'), ('yacht', 'Yacht-Master'), ('explorer', 'Explorer'),
       ('day-date', 'Day-Date'), ('president', 'Day-Date'), ('lady', 'Lady-Datejust'), ('datejust', 'Datejust'),
       ('oyster perpetual', 'Oyster Perpetual'), ('air', 'Air-King'), ('milgauss', 'Milgauss'), ('cellini', 'Cellini'),
       ('1908', 'Perpetual 1908'), ('land', 'Land-Dweller'), ('date', 'Datejust')]


def fam(x):
    x = str(x).lower()
    for k, v in FAM:
        if k in x:
            return v
    return 'Other'


SPORT = {'Daytona', 'Submariner', 'GMT-Master', 'Sea-Dweller', 'Yacht-Master', 'Explorer', 'Sky-Dweller', 'Air-King',
         'Milgauss', 'Land-Dweller'}


def metal(ref):
    num = re.match(r'[0-9]+', ref).group(0)
    if len(num) < 5:
        return 'vintage'
    d = num[-1]
    return {'0': 'steel', '1': 'two-tone', '2': 'steel', '3': 'two-tone', '4': 'steel', '5': 'gold', '6': 'platinum',
            '7': 'gold', '8': 'gold', '9': 'gold'}[d]


refs = sorted(r for r in set(s22.index) | set(s25.index) | set(s26.index) if isinstance(r, str) and re.match(r'[0-9]+', r))
st = pd.DataFrame(index=refs)
st['family'] = [fam(s26.family.get(r) if r in s26.index else (s22.family22.get(r) if r in s22.index else '')) for r in refs]
for r in refs:  # fallback via RRP collection
    if st.at[r, 'family'] == 'Other' and r in rrp.index:
        st.at[r, 'family'] = fam(rrp.coll[r])
st['metal'] = [metal(r) for r in refs]
st['digits'] = [len(re.match(r'[0-9]+', r).group(0)) for r in refs]
st['gen'] = st.digits.map({4: 'vintage', 5: 'neo-vintage', 6: 'modern'}).fillna('vintage')
st['sport'] = st.family.isin(SPORT).astype(int)
st['gemset'] = [int(bool(re.search(r'(G|RBR|SATS|SA|SABR|TBR|PAVE)$', r))) for r in refs]
st['chrono'] = (st.family == 'Daytona').astype(int)
st['gmt'] = st.family.isin(['GMT-Master', 'Sky-Dweller', 'Explorer']).astype(int)  # Explorer II has 24h hand
st['in_rrp2022'] = st.index.isin(rrp.index).astype(int)
st['rrp'] = rrp.rrp.reindex(st.index)
st['prod_year'] = s22.prod_year.reindex(st.index)
dm = s22.diam.reindex(st.index).astype(str).str.extract(r'(\d+)')[0].astype(float)
st['diam'] = rrp['size'].reindex(st.index).fillna(dm)


def snap_feats(s, t, tot_n):
    f = pd.DataFrame(index=s.index)
    f['logp'] = np.log(s['median'])
    f['log_share'] = np.log(s['n'] / tot_n)
    f['n'] = s['n']
    return f


def make_period(a, b, ta, tb, a_name):
    keep = a.index[(a.n >= MINN)].intersection(b.index[b.n >= MINN] if 'n' in b else b.index)
    f = snap_feats(a.loc[keep], ta, a.n.sum()).join(st, how='left')
    f['prem_rrp'] = np.log(np.exp(f.logp) / f.rrp)
    f['age'] = ta - f.prod_year
    fam_med = f.groupby('family').logp.transform('median')
    f['rel_fam'] = f.logp - fam_med
    if 'disp' in a:
        f['disp'] = a.loc[keep, 'disp']
    yrs = tb - ta
    f['ret'] = (np.log(b.loc[keep, 'median']) - f.logp) / yrs  # annualised log return
    f['ret_xs'] = f.ret - f.ret.median()
    f['ret_rank'] = f.ret.rank(pct=True)
    f['ret_xfam'] = f.ret - f.groupby('family').ret.transform('median')
    f['period'] = a_name
    return f


P1 = make_period(s22, s25, T['22'], T['25'], '2022-25')
P2 = make_period(s25, s26, T['25'], T['26'], '2025-26')
# momentum (only knowable for P2) and dispersion carry-over
P2['mom'] = (P2.logp - np.log(s22['median'].reindex(P2.index))) / (T['25'] - T['22'])
P2['share_chg'] = P2.log_share - np.log(s22.n.reindex(P2.index) / s22.n.sum())
# P2 is limited to refs covered by Timepiece Hunter (150 refs). Same universe filter for P1 variant:
P1_same = P1[P1.index.isin(P2.index)]
print('P1 n', len(P1), 'P1 restricted', len(P1_same), 'P2 n', len(P2))
print('median annual ret P1 %.3f  P2 %.3f' % (P1.ret.median(), P2.ret.median()))

NUM = ['logp', 'log_share', 'prem_rrp', 'age', 'rel_fam', 'sport', 'gemset', 'chrono', 'gmt', 'in_rrp2022', 'diam']
CAT = ['family', 'metal', 'gen']


def design(df, cols_ref=None):
    X = df[NUM].copy()
    for c in ['prem_rrp', 'age', 'diam']:
        X[c + '_na'] = X[c].isna().astype(int)
    X = pd.concat([X, pd.get_dummies(df[CAT], dtype=float)], axis=1)
    if cols_ref is not None:
        X = X.reindex(columns=cols_ref, fill_value=0)
    return X


def fill(X, med):
    return X.fillna(med)


def ic(y, p):
    return spearmanr(y, p).statistic


def boot_ic(y, p, B=2000):
    y, p = np.asarray(y), np.asarray(p)
    v = [ic(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))]
    return np.nanpercentile(v, [5, 95])


def spread(y, p, q=5):
    d = pd.DataFrame({'y': y, 'p': p})
    d['b'] = pd.qcut(d.p.rank(method='first'), q, labels=False)
    m = d.groupby('b').y.mean()
    return m.iloc[-1] - m.iloc[0], m.values


results = []
preds_store = {}


def evaluate(name, label, train, test, model_kind):
    Xtr = design(train)
    Xte = design(test, Xtr.columns)
    med = Xtr.median()
    Xtr, Xte = fill(Xtr, med), fill(Xte, med)
    ytr, yte = train[label].values, test[label].values
    if model_kind == 'ridge':
        mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
        m = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit((Xtr - mu) / sd, ytr)
        p = m.predict((Xte - mu) / sd)
    elif model_kind == 'gbm':
        m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=0).fit(Xtr, ytr)
        p = m.predict(Xte)
    elif model_kind == 'rf':
        m = RandomForestRegressor(n_estimators=500, min_samples_leaf=10, max_features=0.5, random_state=0,
                                  n_jobs=2).fit(Xtr, ytr)
        p = m.predict(Xte)
    lo, hi = boot_ic(yte, p)
    sp, buckets = spread(test['ret'].values, p)
    results.append(dict(experiment=name, label=label, model=model_kind, n_train=len(train), n_test=len(test),
                        rank_ic=ic(yte, p), ic_lo=lo, ic_hi=hi, ic_on_raw_ret=ic(test['ret'], p),
                        top_minus_bottom_q=sp, buckets=list(np.round(buckets, 4))))
    preds_store[(name, label, model_kind)] = pd.Series(p, index=test.index)
    return m


for label in ['ret', 'ret_rank', 'ret_xfam']:
    for mk in ['ridge', 'gbm', 'rf']:
        evaluate('OOT: train 2022-25 (wide) -> test 2025-26', label, P1, P2, mk)
        evaluate('OOT: train 2022-25 (same 150 refs) -> test 2025-26', label, P1_same, P2, mk)

# --- single-factor signals in the test period (no fitting): which raw features rank 2025-26 returns?
single = []
for c in ['logp', 'log_share', 'prem_rrp', 'age', 'rel_fam', 'sport', 'gemset', 'in_rrp2022', 'diam', 'disp', 'mom',
          'share_chg']:
    d = P2[[c, 'ret']].dropna()
    d1 = P1[[c, 'ret']].dropna() if c in P1 else None
    single.append(dict(feature=c, ic_2025_26=ic(d[c], d.ret), n_2025_26=len(d),
                       ic_2022_25=(ic(d1[c], d1.ret) if d1 is not None and len(d1) > 10 else np.nan),
                       n_2022_25=(len(d1) if d1 is not None else 0)))
single = pd.DataFrame(single)

# --- classification labels: top tercile (holds/appreciates best) and bottom tercile (worst losers)
cls = []
for lab, fn in [('top_tercile', lambda r: r >= r.quantile(2 / 3)), ('bottom_tercile', lambda r: r <= r.quantile(1 / 3))]:
    ytr, yte = fn(P1.ret).astype(int), fn(P2.ret).astype(int)
    Xtr = design(P1); Xte = design(P2, Xtr.columns); med = Xtr.median(); Xtr, Xte = fill(Xtr, med), fill(Xte, med)
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    lr = LogisticRegressionCV(Cs=10, max_iter=5000).fit((Xtr - mu) / sd, ytr)
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                                        random_state=0).fit(Xtr, ytr)
    cls.append(dict(label=lab, base_rate=yte.mean(), auc_logit=roc_auc_score(yte, lr.predict_proba((Xte - mu) / sd)[:, 1]),
                    auc_gbm=roc_auc_score(yte, gb.predict_proba(Xte)[:, 1])))
cls = pd.DataFrame(cls)

# --- momentum-augmented model can only be tested by CV inside P2 (grouped by family to limit leakage)
from sklearn.model_selection import GroupKFold
P2m = P2.copy()
NUM2 = NUM + ['mom', 'share_chg']
cv_rows = []
for feats_name, cols in [('static+level', NUM), ('+momentum', NUM2)]:
    X = pd.concat([P2m[cols], pd.get_dummies(P2m[CAT], dtype=float)], axis=1)
    X = X.fillna(X.median())
    pred = pd.Series(np.nan, index=P2m.index)
    for tr, te in GroupKFold(5).split(X, groups=P2m.family):
        mu, sd = X.iloc[tr].mean(), X.iloc[tr].std().replace(0, 1)
        m = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit((X.iloc[tr] - mu) / sd, P2m.ret.iloc[tr])
        pred.iloc[te] = m.predict((X.iloc[te] - mu) / sd)
    cv_rows.append(dict(features=feats_name, cv='GroupKFold by family within 2025-26', rank_ic=ic(P2m.ret, pred)))
cvdf = pd.DataFrame(cv_rows)

res = pd.DataFrame(results)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(res.drop(columns='buckets').round(3).to_string())
print(single.round(3).to_string())
print(cls.round(3).to_string())
print(cvdf.round(3).to_string())

# ---------- final model: pool both periods, predict forward from Nov-2026 snapshot
s26f = s26.copy()
cur = snap_feats(s26f, T['26'], s26f.n.sum()).join(st, how='left')
cur['prem_rrp'] = np.log(np.exp(cur.logp) / cur.rrp)
cur['age'] = T['26'] - cur.prod_year
cur['rel_fam'] = cur.logp - cur.groupby('family').logp.transform('median')
pool = pd.concat([P1, P2])
pool['ret_rank'] = pool.groupby('period').ret.rank(pct=True)
Xp = design(pool); Xc = design(cur, Xp.columns); med = Xp.median(); Xp, Xc = fill(Xp, med), fill(Xc, med)
mu, sd = Xp.mean(), Xp.std().replace(0, 1)
rid = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit((Xp - mu) / sd, pool.ret_rank)
gbm = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                                    l2_regularization=1.0, random_state=0).fit(Xp, pool.ret_rank)
cur['score_ridge'] = rid.predict((Xc - mu) / sd)
cur['score_gbm'] = gbm.predict(Xc)
cur['score'] = (cur.score_ridge.rank(pct=True) + cur.score_gbm.rank(pct=True)) / 2
cur['price_2026'] = s26f['median']
cur['ret_2025_26'] = P2.ret.reindex(cur.index)
cur['ret_2022_25'] = P1.ret.reindex(cur.index)
coef = pd.Series(rid.coef_, index=Xp.columns).sort_values()
print(coef.round(3).to_string())
out = cur.sort_values('score', ascending=False)[['family', 'metal', 'gen', 'price_2026', 'prem_rrp', 'log_share',
                                                 'ret_2022_25', 'ret_2025_26', 'score_ridge', 'score_gbm', 'score']]
out.to_csv(W + 'ranking_2026.csv')
print(out.head(25).round(3).to_string()); print(out.tail(15).round(3).to_string())
res.to_csv(W + 'results.csv', index=False); single.to_csv(W + 'single.csv', index=False)
cls.to_csv(W + 'cls.csv', index=False); cvdf.to_csv(W + 'cv.csv', index=False); coef.to_csv(W + 'coef.csv')
P1.to_csv(W + 'P1.csv'); P2.to_csv(W + 'P2.csv')
