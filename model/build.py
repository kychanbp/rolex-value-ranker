"""Build reference-level price snapshots: Chrono24 Nov-2022, Chrono24 Jan/Feb-2025, Timepiece Hunter Nov-2026."""
import re, glob
import numpy as np, pandas as pd

D = '/home/claude/data/'
OUT = '/home/claude/work/'
SUFFIX = r'(LN|LV|LB|BLNR|BLRO|CHNR|GRNR|VTNR|NG|RBR|SATS|TBR|PAVE|G|A|LEMANS|TBK|SABR|TRBR|SA|SABLV|BKSO|TBRL|DB|MR|VE|OR|J)?'
REF_RE = re.compile(r'(?<![\d.])(\d{4,6})(?:-\d{4})?\s?(' + SUFFIX[1:-2] + r')?(?![\dA-Za-z])', re.I)


def norm_ref(x):
    if not isinstance(x, str):
        return None
    m = REF_RE.search(x.upper().replace(' ', ''))
    if not m:
        m = REF_RE.search(x.upper())
    if not m:
        return None
    num, suf = m.group(1), (m.group(2) or '').upper()
    return num + suf


def summarise(df, ref_col='ref', price_col='price'):
    g = df.groupby(ref_col)[price_col]
    s = pd.DataFrame({'median': g.median(), 'n': g.size(),
                      'disp': g.quantile(.75) / g.quantile(.25) - 1})
    return s


# ---- Chrono24 Nov-2022 (vittoriohaardt)
c22 = pd.read_csv(D + 'vittoriohaardt_rolex-on-chrono24/rolex_scaper_clean.csv')
c22['ref'] = c22['reference number'].map(norm_ref)
c22 = c22[c22.price.between(1500, 2_000_000)]
c22['bp'] = c22['scope of delivery'].fillna('').str.contains('Original box, original papers').astype(int)
c22['unworn'] = c22['condition'].fillna('').str.contains('Unworn|New', case=False).astype(int)
s22 = summarise(c22)
extra = c22.groupby('ref').agg(bp22=('bp', 'mean'), unworn22=('unworn', 'mean'),
                               prod_year=('year of production', 'median'),
                               material=('case material', lambda x: x.mode().iat[0] if len(x.mode()) else None),
                               diam=('case diameter', lambda x: x.mode().iat[0] if len(x.mode()) else None),
                               family22=('model', lambda x: x.mode().iat[0] if len(x.mode()) else None))
s22 = s22.join(extra)

# ---- Chrono24 Jan/Feb-2025 (jaepin): name + price, dedupe by url
fr = []
for f in sorted(glob.glob(D + 'jaepin_rolex-watch-listings/*.csv')):
    fr.append(pd.read_csv(f, usecols=['date', 'name', 'price', 'url']))
c25 = pd.concat(fr).dropna(subset=['price'])
c25 = c25.sort_values('date').drop_duplicates('url', keep='last')
c25['ref'] = c25['name'].map(norm_ref)
c25 = c25[c25.price.between(1500, 2_000_000)]
print('2025 unique listings', len(c25), 'with ref', c25.ref.notna().mean().round(3))
s25 = summarise(c25.dropna(subset=['ref']))

# ---- Timepiece Hunter Nov-2026 worldwide median asking
th = pd.read_csv('/home/claude/timepiecehunter/used-rolex-prices/2026-11/reference_country_prices.csv')
th['ref'] = th['reference'].astype(str).map(norm_ref)
s26 = th.groupby('ref').agg(median=('worldwide_median_usd', 'first'), n=('listings', 'sum'),
                            n_countries=('country_code', 'nunique'), family=('model', 'first'),
                            country_spread=('gap_percent', lambda x: x.std()))

# ---- retail list prices (2022 RRP file, standard dial, min per ref)
rr = pd.read_csv(D + 'vittoriohaardt_rolex-retail-prices/Prezzi_Originali_puliti.csv', sep=';')
rr['ref'] = rr['Reference'].astype(str).map(norm_ref)
rr['RRP'] = pd.to_numeric(rr['RRP'], errors='coerce')
rrp = rr.groupby('ref').agg(rrp=('RRP', 'min'), size=('Size', 'first'), coll=('Collection', 'first'),
                            complication=('Complication', lambda x: x.dropna().iat[0] if x.notna().any() else ''))

for name, s in [('s22', s22), ('s25', s25), ('s26', s26), ('rrp', rrp)]:
    s.to_csv(OUT + name + '.csv')
    print(name, s.shape)

# Coverage of 2026 refs in the earlier snapshots (min 5 listings)
k22 = set(s22[s22.n >= 5].index); k25 = set(s25[s25.n >= 5].index); k26 = set(s26.index)
print('2026 refs', len(k26), 'in22', len(k26 & k22), 'in25', len(k26 & k25), 'all3', len(k26 & k22 & k25))
print('22&25', len(k22 & k25))
