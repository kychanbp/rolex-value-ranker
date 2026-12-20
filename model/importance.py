import io, contextlib, warnings
warnings.filterwarnings('ignore')
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('/home/claude/scripts/model.py').read(), g)
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
P1, P2, design, fill = g['P1'], g['P2'], g['design'], g['fill']
Xtr = design(P1); Xte = design(P2, Xtr.columns); med = Xtr.median()
Xtr, Xte = fill(Xtr, med), fill(Xte, med)
ytr, yte = P1.ret.values, P2.ret.values
mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
rid = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit((Xtr-mu)/sd, ytr)
gbm = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(Xtr, ytr)
pred = {'ridge': lambda X: rid.predict((X-mu)/sd), 'gbm': lambda X: gbm.predict(X)}
groups = {}
for c in Xtr.columns:
    k = c.split('_')[0] if c.startswith(('family_', 'metal_', 'gen_')) else c.replace('_na', '')
    groups.setdefault(k, []).append(c)
rng = np.random.default_rng(1)
rows = []
for name, f in pred.items():
    base = spearmanr(yte, f(Xte)).statistic
    for k, cols in groups.items():
        drops = []
        for _ in range(30):
            Xp = Xte.copy(); idx = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].values[idx]
            drops.append(base - spearmanr(yte, f(Xp)).statistic)
        rows.append(dict(model=name, feature=k, drop=np.mean(drops)))
imp = pd.DataFrame(rows).pivot(index='feature', columns='model', values='drop')
imp['avg'] = imp.mean(axis=1)
print(imp.sort_values('avg', ascending=False).round(3))
