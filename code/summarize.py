"""Turn raw per-trial outcomes (../data/raw/*.npz) into summary CSVs (data/summary_mtd.csv and others).
Usage: python3 summarize.py
Formatted tables are written to a temporary folder. Confidence intervals are 95% percentile
bootstrap intervals over trials (1000 resamples); MTD = smallest N at which the monotone (isotonic) success curve
reaches 90%, with log-linear interpolation between checkpoints."""
import os, glob, csv, numpy as np
from stats_util import mtd, mtd_ci, ratio_ci, pav
RAW = '../data/raw/'; OUT = __import__('tempfile').mkdtemp() + '/'; DAT = '../data/'
os.makedirs(OUT, exist_ok=True)

def load(name):
    p = RAW + name + '.npz'
    return np.load(p) if os.path.exists(p) else None

def fnum(x):
    if x == float('inf'): return r'$>$'
    if x >= 1000: return '{:,.0f}'.format(x)
    if x >= 100: return '{:.0f}'.format(x)
    if x >= 20: return '{:.0f}'.format(x)
    return '{:.1f}'.format(x)

def cell(grid, o, B=1000, seed=0):
    """MTD with CI as a formatted string; if never reached, '>Nmax'."""
    p, lo, hi = mtd_ci(grid, o, B=B, seed=seed)
    if p == float('inf'): return r'$>{:,}$'.format(int(grid[-1])), p, lo, hi
    hi_s = ('$\\infty$' if hi == float('inf') else fnum(hi))
    return '%s [%s--%s]' % (fnum(p), fnum(lo), hi_s), p, lo, hi

rows_csv = []
def rec(table, label, p, lo, hi, trials, nmax):
    rows_csv.append([table, label, p, lo, hi, trials, nmax])

SIG = [1, 2, 4, 8, 16]
# ---------------- Table: unprotected success rate ----------------
cols = [3, 8, 20, 50, 120, 300, 1000]
L = [r'\begin{tabular}{r' + 'c' * len(cols) + '}', r'\toprule', r'$\sigma$ \textbackslash{} $N$ & ' + ' & '.join(str(c) for c in cols) + r' \\', r'\midrule']
for sg in SIG:
    z = load('unprot_s%d' % sg)
    if z is None: continue
    g = list(z['grid']); sr = z['tol3'].mean(0); out = []
    for c in cols:
        out.append('%.2f' % sr[g.index(c)] if c in g else '--')
    L.append('%d & %s \\\\' % (sg, ' & '.join(out)))
L += [r'\bottomrule', r'\end{tabular}']
open(OUT + 'tab_sr.tex', 'w').write('\n'.join(L) + '\n')

# ---------------- Table: headline MTD (unprotected, masked exact, masked sign-tolerant) ----------------
L = [r'\begin{tabular}{rcccc}', r'\toprule',
     r'$\sigma$ & Unprotected, 1st order & Masked, 2nd order, exact $s$ & Masked, 2nd order, up to sign & Exact / unprot. \\', r'\midrule']
base = {}
for sg in SIG:
    zu = load('unprot_s%d' % sg); zm = load('mask_s%d' % sg)
    if zu is None: continue
    cu, pu, lu, hu = cell(zu['grid'], zu['tol3'], seed=sg); rec('mtd_unprot3', 'sigma=%d' % sg, pu, lu, hu, zu['tol3'].shape[0], zu['grid'][-1]); base[sg] = (pu, zu)
    c1, p1, l1, h1 = cell(zu['grid'], zu['tol1'], seed=sg + 10); rec('mtd_unprot1', 'sigma=%d' % sg, p1, l1, h1, zu['tol1'].shape[0], zu['grid'][-1])
    if zm is None:
        L.append('%d & %s & -- & -- & -- \\\\' % (sg, cu)); continue
    ce, pe, le, he = cell(zm['grid'], zm['strict'], seed=sg + 20); rec('mtd_mask_exact', 'sigma=%d' % sg, pe, le, he, zm['strict'].shape[0], zm['grid'][-1])
    ct, pt, lt, ht = cell(zm['grid'], zm['tol'], seed=sg + 30); rec('mtd_mask_tol', 'sigma=%d' % sg, pt, lt, ht, zm['tol'].shape[0], zm['grid'][-1])
    if pe < float('inf'):
        rr = ratio_ci((zm['grid'], zu['grid']), zm['strict'], zu['tol3'])
        rs = '%.0f$\\times$' % (pe / pu)
    else:
        rs = '$>%.0f\\times$' % (zm['grid'][-1] / pu)
    L.append('%d & %s & %s & %s & %s \\\\' % (sg, cu, ce, ct, rs))
L += [r'\bottomrule', r'\end{tabular}']
open(OUT + 'tab_mtd.tex', 'w').write('\n'.join(L) + '\n')

# ---------------- Table: exact versus sign-tolerant success at selected N ----------------
sel = {1: [20, 50, 120, 300, 1000, 4000], 2: [50, 120, 300, 1000, 3000, 10000], 4: [200, 500, 2000, 5000, 10000, 40000],
       8: [1000, 5000, 10000, 30000, 100000], 16: [5000, 20000, 50000, 100000, 150000]}
L = [r'\begin{tabular}{rrcc}', r'\toprule', r'$\sigma$ & $N$ & Exact SR & Up-to-sign SR \\', r'\midrule']
first = True
for sg in SIG:
    z = load('mask_s%d' % sg)
    if z is None: continue
    if not first: L.append(r'\midrule')
    first = False
    g = list(z['grid']); st = z['strict'].mean(0); tl = z['tol'].mean(0); lab = str(sg)
    for n in sel[sg]:
        if n in g or True:
            j = int(np.argmin(np.abs(np.log(np.array(g)) - np.log(n))))
            if abs(np.log(g[j] / n)) > 0.06: continue
            L.append('%s & %s & %.2f & %.2f \\\\' % (lab, '{:,}'.format(int(g[j])), st[j], tl[j])); lab = ''
L += [r'\bottomrule', r'\end{tabular}']
open(OUT + 'tab_sign.tex', 'w').write('\n'.join(L) + '\n')

# ---------------- Tables: shuffling at sigma = 2 and sigma = 8 ----------------
def shuf_table(sg, ws, fname):
    z1 = load('shuf_s%d_w1' % sg)
    if z1 is None: return
    L = [r'\begin{tabular}{rcccc}', r'\toprule', r'$w$ & Fixed slot & Integrated & Fixed / base & Integrated / base \\', r'\midrule']
    for w in ws:
        z = load('shuf_s%d_w%d' % (sg, w))
        if z is None: continue
        cF, pF, lF, hF = cell(z['grid'], z['tolF'], seed=w); cI, pI, lI, hI = cell(z['grid'], z['tolI'], seed=w + 100)
        rec('shuf_s%d_fixed' % sg, 'w=%d' % w, pF, lF, hF, z['tolF'].shape[0], z['grid'][-1]); rec('shuf_s%d_int' % sg, 'w=%d' % w, pI, lI, hI, z['tolI'].shape[0], z['grid'][-1])
        if w == 1: rF = rI = '1'
        else:
            a = ratio_ci((z['grid'], z1['grid']), z['tolF'], z1['tolF']); b = ratio_ci((z['grid'], z1['grid']), z['tolI'], z1['tolI'])
            rF = '%.1f [%.1f--%.1f]' % (pF / mtd(z1['grid'], z1['tolF'].mean(0)), a[0], a[1]); rI = '%.1f [%.1f--%.1f]' % (pI / mtd(z1['grid'], z1['tolI'].mean(0)), b[0], b[1])
        L.append('%d & %s & %s & %s & %s \\\\' % (w, cF if w > 1 else cF, cI, rF, rI))
    L += [r'\bottomrule', r'\end{tabular}']
    open(OUT + fname, 'w').write('\n'.join(L) + '\n')
shuf_table(2, [1, 2, 4, 8, 16], 'tab_shuf.tex')
shuf_table(8, [1, 2, 4, 8], 'tab_shuf8.tex')

# ---------------- Table: masked and shuffled, shared versus independent permutations (sigma = 2) ----------------
L = [r'\begin{tabular}{rcccc}', r'\toprule', r'$w$ & Shared perm., fixed slot & Shared perm., integrated & Indep. perms., integrated & Indep. / shared \\', r'\midrule']
zm = load('mask_s2')
if zm is not None:
    cE, pE, lE, hE = cell(zm['grid'], zm['strict'], seed=22)
    L.append('1 (masked only) & \\multicolumn{3}{c}{%s} & -- \\\\' % cE)
for w in (2, 4, 8):
    a = load('maskshuf_shared_w%d' % w); b = load('maskshuf_indep_w%d' % w)
    if a is None or b is None: continue
    cF, pF, lF, hF = cell(a['grid'], a['strictF'], seed=w); cS, pS, lS, hS = cell(a['grid'], a['strictI'], seed=w + 1); cI, pI, lI, hI = cell(b['grid'], b['strictI'], seed=w + 2)
    rec('ms_shared_fixed_exact', 'w=%d' % w, pF, lF, hF, a['strictF'].shape[0], a['grid'][-1]); rec('ms_shared_int_exact', 'w=%d' % w, pS, lS, hS, a['strictI'].shape[0], a['grid'][-1]); rec('ms_indep_int_exact', 'w=%d' % w, pI, lI, hI, b['strictI'].shape[0], b['grid'][-1])
    cFt, pFt, _, _ = cell(a['grid'], a['tolF'], seed=w); cSt, pSt, _, _ = cell(a['grid'], a['tolI'], seed=w + 1); cIt, pIt, _, _ = cell(b['grid'], b['tolI'], seed=w + 2)
    rec('ms_shared_fixed_tol', 'w=%d' % w, pFt, 0, 0, a['tolF'].shape[0], a['grid'][-1]); rec('ms_shared_int_tol', 'w=%d' % w, pSt, 0, 0, a['tolI'].shape[0], a['grid'][-1]); rec('ms_indep_int_tol', 'w=%d' % w, pIt, 0, 0, b['tolI'].shape[0], b['grid'][-1])
    rr = '--' if (pS == float('inf') or pI == float('inf')) else '%.1f' % (pI / pS)
    L.append('%d & %s & %s & %s & %s \\\\' % (w, cF, cS, cI, rr))
L += [r'\bottomrule', r'\end{tabular}']
open(OUT + 'tab_ms.tex', 'w').write('\n'.join(L) + '\n')
# companion up-to-sign values
L = [r'\begin{tabular}{rccc}', r'\toprule', r'$w$ & Shared, fixed slot & Shared, integrated & Indep., integrated \\', r'\midrule']
for w in (2, 4, 8):
    a = load('maskshuf_shared_w%d' % w); b = load('maskshuf_indep_w%d' % w)
    if a is None or b is None: continue
    L.append('%d & %s & %s & %s \\\\' % (w, cell(a['grid'], a['tolF'], seed=w)[0], cell(a['grid'], a['tolI'], seed=w + 1)[0], cell(b['grid'], b['tolI'], seed=w + 2)[0]))
L += [r'\bottomrule', r'\end{tabular}']
open(OUT + 'tab_ms_tol.tex', 'w').write('\n'.join(L) + '\n')

with open(DAT + 'summary_mtd.csv', 'w', newline='') as f:
    wr = csv.writer(f); wr.writerow(['table', 'label', 'mtd', 'ci_lo', 'ci_hi', 'trials', 'nmax']); wr.writerows(rows_csv)
print('done', len(rows_csv), 'rows')
