"""Tables from the analytical-validation and cost CSVs (revision). Usage: python3 summarize2.py (run after summarize.py)."""
import csv, os, numpy as np
D = '../data/'; OUT = __import__('tempfile').mkdtemp() + '/'
def rd(n):
    with open(D + n) as f: return list(csv.DictReader(f))
f = float
def wr(name, lines): open(OUT + name, 'w').write('\n'.join(lines) + '\n')
sm = {(r['table'], r['label']): r for r in rd('summary_mtd.csv')}

# ---- Table: validation of Lemma 1 / Theorem 2 (corrected closed form) ----
e5 = rd('e5_validation.csv'); n = 4e5
L = [r'\begin{tabular}{rccccc}', r'\toprule', r'$\sigma$ & $\hat\rho_1$ (sim.) & $\rho_1$ (Lemma~\ref{lem:noise}) & $\hat\rho_2$ (sim.) & $\rho_2$ (Thm.~\ref{thm:second}) & Dev. \\', r'\midrule']
for s in (1, 2, 4, 8, 16, 32):
    a = [r for r in e5 if r['test'] == 'lemma_corr' and f(r['param']) == s][0]; b = [r for r in e5 if r['test'] == 'second_order' and f(r['param']) == s][0]
    dev = (f(b['empirical']) - f(b['theory_corrected'])) / f(b['theory_corrected']) * 100
    L.append('%d & %.4f & %.4f & %.4f & %.4f & %+.1f\\%% \\\\' % (s, f(a['empirical']), f(a['theory']), f(b['empirical']), f(b['theory_corrected']), dev))
L += [r'\bottomrule', r'\end{tabular}']; wr('tab_val_noise.tex', L)

# ---- Table: Theorem 1, single point on both sides ----
t1 = rd('e9_theorem1_inputs.csv')
L = [r'\begin{tabular}{rccccc}', r'\toprule', r'$\sigma$ & $\rho_c$ & $\rho_g$ & Thm.~1 bound & Observed, same point & Observed, 3 points \\', r'\midrule']
for r in t1:
    s = int(f(r['sigma'])); o1 = sm[('mtd_unprot1', 'sigma=%d' % s)]; o3 = sm[('mtd_unprot3', 'sigma=%d' % s)]
    L.append('%d & %.3f & %.3f & %.1f & %.1f [%.1f--%.1f] & %.1f \\\\' % (s, f(r['rho_c_median']), f(r['rho_g_median']), f(r['N_thm1_rhog_median']), f(o1['mtd']), f(o1['ci_lo']), f(o1['ci_hi']), f(o3['mtd'])))
L += [r'\bottomrule', r'\end{tabular}']; wr('tab_thm1.tex', L)

# ---- Table: TVLA prediction ----
pred = rd('e9_tvla_transition_pred.csv'); obs = {int(f(r['N_per_class'])): f(r['max_abs_t']) for r in rd('e4_tvla_vs_N.csv') if r['config'] == 'masked_trans'}
L = [r'\begin{tabular}{rccc}', r'\toprule', r'$N$ per class & Predicted max $|t|$ & Observed max $|t|$ & Difference \\', r'\midrule']
for r in pred:
    N = int(f(r['N_per_class'])); p = f(r['pred_mean_max_t']); o = obs[N]
    L.append('{:,} & {:.1f} $\\pm$ {:.1f} & {:.1f} & {:+.1f}\\%\\\\'.format(N, p, f(r['pred_sd']), o, (o - p) / p * 100))
L += [r'\bottomrule', r'\end{tabular}']; wr('tab_tvlapred.tex', L)

# ---- Table: gamma sensitivity ----
L = [r'\begin{tabular}{ccc}', r'\toprule', r'$\gamma$ & Predicted max $|t|$ & Observed max $|t|$ \\', r'\midrule']
for r in rd('e9_gamma_sensitivity.csv'): L.append('%.2f & %.1f & %.1f \\\\' % (f(r['gamma']), f(r['pred_max_t_20000']), f(r['obs_max_t_20000'])))
L += [r'\bottomrule', r'\end{tabular}']; wr('tab_gamma.tex', L)

# ---- Table: cost (secret path) ----
cost = rd('e6_cost.csv')
L = [r'\begin{tabular}{llrcc}', r'\toprule', r'Configuration & $w$ & Cycles & Overhead & With public NTT \\', r'\midrule']
for r in cost:
    c = r['config']; lab = c.replace('masked+shuffled (shared permutation)', 'masked+shuffled, shared').replace('masked+shuffled (independent permutations)', 'masked+shuffled, indep.')
    w = '--' if r['w'] == '1' else r['w']
    L.append('%s & %s & {:,} & %.2f$\\times$ & %.2f$\\times$ \\\\'.replace('{:,}', '%s') % (lab, w, '{:,}'.format(int(f(r['cycles']))), f(r['overhead']), f(r['overhead_incl_public_ntt'])))
L += [r'\bottomrule', r'\end{tabular}']; wr('tab_cost.tex', L)

# ---- Table: sensitivity to the cost of randomness and to kernel speed ----
sens = rd('e6b_cost_sensitivity.csv')
cfgs = [('shuffled', '8', 'Shuffled $w{=}8$'), ('masked', '1', 'Masked'), ('masked+shuffled (shared permutation)', '8', 'Masked+shuf. $w{=}8$, shared'), ('masked+shuffled (independent permutations)', '8', 'Masked+shuf. $w{=}8$, indep.')]
Rs = sorted(set(f(r['R']) for r in sens)); fs = sorted(set(f(r['f']) for r in sens), reverse=True)
L = [r'\begin{tabular}{l' + 'c' * (len(Rs) * len(fs)) + '}', r'\toprule', r' & ' + ' & '.join('\\multicolumn{%d}{c}{$f=%.1f$}' % (len(Rs), x) for x in fs) + r' \\',
     'Configuration & ' + ' & '.join('$R{=}%d$' % x for x in Rs) * len(fs) .__class__('') if False else 'Configuration & ' + ' & '.join(' & '.join('$R{=}%d$' % x for x in Rs) for _ in fs) + r' \\', r'\midrule']
for c, w, lab in cfgs:
    cells = []
    for fv in fs:
        for R in Rs:
            r = [x for x in sens if x['config'] == c and x['w'] == w and f(x['R']) == R and f(x['f']) == fv][0]; cells.append('%.2f' % f(r['overhead']))
    L.append(lab + ' & ' + ' & '.join(cells) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']; wr('tab_costsens.tex', L)

# ---- Table: trade-off (exact-coefficient traces) at sigma=2, integrated attacker ----
def g(t, l): return sm.get((t, l))
rows = [('Unprotected', '--', 1.0, g('mtd_unprot3', 'sigma=2'))]
shuf = {int(f(r['w'])): f(r['overhead']) for r in cost if r['config'] == 'shuffled'}
for w in (2, 4, 8, 16): rows.append(('Shuffled', str(w), shuf[w], g('shuf_s2_int', 'w=%d' % w)))
mk = [r for r in cost if r['config'] == 'masked'][0]
rows.append(('Masked', '--', f(mk['overhead']), g('mtd_mask_exact', 'sigma=2')))
for w in (2, 4, 8):
    ov = [f(r['overhead']) for r in cost if r['config'].startswith('masked+shuffled (shared') and int(f(r['w'])) == w][0]
    rows.append(('Masked + shuffled, shared', str(w), ov, g('ms_shared_int_exact', 'w=%d' % w)))
    ov = [f(r['overhead']) for r in cost if r['config'].startswith('masked+shuffled (indep') and int(f(r['w'])) == w][0]
    rows.append(('Masked + shuffled, indep.', str(w), ov, g('ms_indep_int_exact', 'w=%d' % w)))
base = f(g('mtd_unprot3', 'sigma=2')['mtd'])
L = [r'\begin{tabular}{llccc}', r'\toprule', r'Configuration & $w$ & Overhead & Traces (90\%) & Gain \\', r'\midrule']
for lab, w, ov, r in rows:
    if r is None: continue
    m = f(r['mtd'])
    if m == float('inf'): L.append('%s & %s & %.2f$\\times$ & $>$%s & $>$%.0f$\\times$ \\\\' % (lab, w, ov, '{:,}'.format(int(f(r['nmax']))), f(r['nmax']) / base))
    else: L.append('%s & %s & %.2f$\\times$ & %s & %.0f$\\times$ \\\\' % (lab, w, ov, '{:,.0f}'.format(m), m / base))
L += [r'\bottomrule', r'\end{tabular}']; wr('tab_sc.tex', L)
print('ok')

# ---- Table: leakage test of the inverse transform (fixed public operand) ----
rows = rd('e4b_tvla_intt.csv'); lay = rd('e4b_tvla_intt_layers.csv')
names = {'intt_unprotected': 'Unprotected', 'intt_shuffled8': 'Shuffled ($w{=}8$)', 'intt_masked': 'Masked (ideal)'}
Ns = [500, 1000, 2000, 5000, 10000, 20000]
L = [r'\begin{tabular}{lrrrrrrc}', r'\toprule', 'Configuration & ' + ' & '.join('{:,}'.format(n) for n in Ns) + r' & Verdict \\', r'\midrule']
for c, lab in names.items():
    v = {int(f(r['N_per_class'])): f(r['max_abs_t']) for r in rows if r['config'] == c}
    L.append(lab + ' & ' + ' & '.join('%.1f' % v[n] for n in Ns) + ' & ' + ('pass' if v[20000] < 4.5 else 'FAIL') + r' \\')
L += [r'\bottomrule', r'\end{tabular}']; wr('tab_tvla_intt.tex', L)
L = [r'\begin{tabular}{lrrrrrrrr}', r'\toprule', r'Configuration & 1 & 2 & 3 & 4 & 5 & 6 & 7 & Scaling \\', r'\midrule']
for c, lab in names.items():
    d = {r['stage']: f(r['max_abs_t']) for r in lay if r['config'] == c}
    L.append(lab + ' & ' + ' & '.join('%.1f' % d[str(i)] for i in range(1, 8)) + ' & %.1f \\\\' % d['scale'])
L += [r'\bottomrule', r'\end{tabular}']; wr('tab_tvla_intt_layers.tex', L)

# ---- Tables: comparison with the literature ----
cc = {(r['config'], int(r['w'])): r for r in cost}
def ov(cfg, w, col='overhead'): return f(cc[(cfg, w)][col])
L = [r'\begin{tabular}{@{}lcccc@{}}', r'\toprule', r'Scheme & Overhead & With public NTT & Scope & Evidence \\', r'\midrule',
     'Ours, shuffled ($w{=}8$) & $%.2f\\times$ & $%.2f\\times$ & secret path & model \\\\' % (ov('shuffled', 8), ov('shuffled', 8, 'overhead_incl_public_ntt')),
     'Ours, masked & $%.2f\\times$ & $%.2f\\times$ & secret path & model \\\\' % (ov('masked', 1), ov('masked', 1, 'overhead_incl_public_ntt')),
     'Ours, masked + shuffled, shared ($w{=}8$) & $%.2f\\times$ & $%.2f\\times$ & secret path & model \\\\' % (ov('masked+shuffled (shared permutation)', 8), ov('masked+shuffled (shared permutation)', 8, 'overhead_incl_public_ntt')),
     r'Bos et al.\ \cite{bos21}, masked & $3.5\times$ & -- & decapsulation & Cortex-M4F \\',
     r'Ait Manssour et al.\ \cite{aitmanssour26} & $1.25\times$ & -- & decapsulation & Cortex-M4 \\',
     r'Bitwise fine shuffling \cite{aitmanssour26} & $1.51\times$ & -- & decapsulation & Cortex-M4 \\',
     r'Nagpal et al.\ \cite{nagpal25}, RNR & $1.63\times$ & -- & forward NTT only & Cortex-M4 \\', r'\bottomrule', r'\end{tabular}']
wr('tab_litover.tex', L)
def g2(t, l): return f(sm[(t, l)]['mtd'])
L = [r'\begin{tabular}{@{}lcccc@{}}', r'\toprule', r'Study and target & Traces & Recovered & Order & Evidence \\', r'\midrule',
     r'Kennaway et al.\ \cite{kennaway25}, unprotected & 179 & key & 1 & Cortex-M4, power \\',
     r'Tosun et al.\ \cite{tosun25}, masked & 2,200 & key & 2 & Cortex-M4 \\',
     r'Tosun et al.\ \cite{tosun25}, masked & 14,500 & key & 3 & Cortex-M4 \\',
     'Ours, unprotected, $\\sigma{=}8$ & %s & one coefficient & 1 & emulation \\\\' % '{:,.0f}'.format(g2('mtd_unprot3', 'sigma=8')),
     'Ours, masked, $\\sigma{=}4$ & %s & one coeff., exact & 2 & emulation \\\\' % '{:,.0f}'.format(g2('mtd_mask_exact', 'sigma=4')),
     'Ours, masked, $\\sigma{=}4$ & %s & one coeff., up to sign & 2 & emulation \\\\' % '{:,.0f}'.format(g2('mtd_mask_tol', 'sigma=4')),
     'Ours, masked, $\\sigma{=}8$ & %s & one coeff., exact & 2 & emulation \\\\' % '{:,.0f}'.format(g2('mtd_mask_exact', 'sigma=8')),
     'Ours, masked, $\\sigma{=}8$ & %s & one coeff., up to sign & 2 & emulation \\\\' % '{:,.0f}'.format(g2('mtd_mask_tol', 'sigma=8')), r'\bottomrule', r'\end{tabular}']
wr('tab_littr.tex', L)
print('ok2')
