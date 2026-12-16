"""Checks added in the revision (all exact enumerations or short simulations, no hardware):
 (1) noise-free variance V of every attacked point and the true correlations of wrong hypotheses (rho_g);
 (2) the evaluation of Theorem 1 with rho_g, per secret and per noise level;
 (3) the exact means of the cross-share transition sample (Proposition 1) and the expected maximum |t| of the stage;
 (4) sensitivity of the transition-leakage test to the weight gamma."""
import csv, numpy as np
from scipy.stats import norm
import lbsca as L, engine as E, ntt_emul as NT
Q = L.Q; T = L.hw_tables()
u_all = L.center(np.arange(Q)); out = {}
# ---------- (1) V and correlations ----------
def exact_h(s, j):
    return L.hw_points(np.full(Q, s), u_all, 0.25)[:, j].astype(np.float64)
_cache = {}
def rho_vec(h, j):
    if j not in _cache:
        Tm = T[j].astype(np.float32); Tc = Tm - Tm.mean(1, keepdims=True); _cache[j] = (Tc, np.linalg.norm(Tc, axis=1))
    Tc, nr = _cache[j]; hc = (h - h.mean()).astype(np.float32)
    with np.errstate(invalid='ignore', divide='ignore'): rv = (Tc @ hc) / (nr * np.linalg.norm(hc))
    return np.nan_to_num(rv, nan=-9.0)           # the hypothesis k = 0 has constant prediction (no correlation defined)
rng = np.random.default_rng(9009)
secrets = [int(L.center(rng.integers(0, Q))) for _ in range(400)]
rows_v = []
for j, name in ((1, 'p = s*u (32-bit)'), (2, 't (quotient estimate)'), (3, 'r (reduced result)')):
    V = []; r0 = []; rg = []; kmax = []
    for s in secrets:
        h = exact_h(s, j); rv = rho_vec(h, j); V.append(h.var()); r0.append(rv[s % Q])
        rr = rv.copy(); rr[s % Q] = -9; kk = int(np.argmax(rr)); rg.append(rr[kk]); kmax.append(kk)
    V = np.array(V); r0 = np.array(r0); rg = np.array(rg)
    rows_v.append([name, np.median(V), V.min(), V.max(), np.median(r0), np.median(rg), np.percentile(rg, 95), rg.max()])
    out[j] = (V, r0, rg)
with open('../data/e9_V_rho.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['point', 'V_median', 'V_min', 'V_max', 'rho0_median', 'rhog_median', 'rhog_p95', 'rhog_max']); w.writerows(rows_v)
for r in rows_v: print(r)
# ---------- (2) Theorem 1 with rho_g for the result point (single-point attack) ----------
Kh = Q; delta = 0.1
zA = norm.ppf(1 - delta / (2 * (Kh - 1))); zB = norm.ppf(1 - delta / 2)
V, r0, rg = out[3]
rows_t = []
for sg in (1, 2, 4, 8, 16):
    att = np.sqrt(V / (V + sg ** 2))
    rc = r0 * att; rgs = rg * att
    n_g0 = 3 + (zA + zB) ** 2 / np.arctanh(rc) ** 2                     # rho_g = 0
    n_g = 3 + ((zA + zB) / (np.arctanh(rc) - np.arctanh(rgs))) ** 2      # with the measured rho_g of this secret
    rows_t.append([sg, np.median(rc), np.median(rgs), np.median(n_g0), np.median(n_g), np.percentile(n_g, 90)])
with open('../data/e9_theorem1_inputs.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['sigma', 'rho_c_median', 'rho_g_median', 'N_thm1_rhog0_median', 'N_thm1_rhog_median', 'N_thm1_rhog_p90']); w.writerows(rows_t)
for r in rows_t: print(r)
# ---------- (3) transition sample: exact means, predicted maximum |t| ----------
def hw_xor_stats():
    s0 = L.center(np.arange(Q)); out_ = {}
    for s in range(-2, 3):
        s1 = L.center(s - s0); h = L.hw16(s0 ^ s1).astype(np.float64); out_[s] = (h.mean(), h.var())
    return out_
st = hw_xor_stats()
with open('../data/e9_prop1_means.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['s', 'mean_HW_xor', 'var_HW_xor']); [w.writerow([s, st[s][0], st[s][1]]) for s in st]
for s in st: print('s', s, st[s])
rng4 = np.random.default_rng(4004); fixed = NT.cbd2(rng4, (256,))
pc = {-2: 1/16, -1: 4/16, 0: 6/16, 1: 4/16, 2: 1/16}
def predicted_t(gamma, sg, Ns, reps=4000):
    mu = {s: gamma * st[s][0] for s in st}; vr = {s: gamma ** 2 * st[s][1] for s in st}
    muR = sum(pc[s] * mu[s] for s in pc)
    vR = sum(pc[s] * vr[s] for s in pc) + sum(pc[s] * (mu[s] - muR) ** 2 for s in pc) + sg ** 2
    d = np.array([(mu[int(f_)] - muR) / np.sqrt(vr[int(f_)] + sg ** 2 + vR) for f_ in fixed])
    rr = np.random.default_rng(77); res = []
    for N in Ns:
        t = np.abs(d[None, :] * np.sqrt(N) + rr.standard_normal((reps, 256)))
        mx = t.max(1); res.append((N, mx.mean(), mx.std()))
    return res
Ns = [500, 1000, 2000, 5000, 10000, 20000]
pred = predicted_t(1.0, 2.0, Ns)
with open('../data/e9_tvla_transition_pred.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['N_per_class', 'pred_mean_max_t', 'pred_sd']); w.writerows(pred)
for p in pred: print(p)
# ---------- (4) sensitivity to gamma (stage S only: 256 transition samples, sigma = 2) ----------
rows_g = []
Ns_save = Ns
for gamma in (0.25, 0.5, 1.0):
    Ns = [100, 200, 500, 1000, 2000, 5000, 10000, 20000]
    rng = np.random.default_rng(4141); acc = [dict(n=0, s=None, s2=None), dict(n=0, s=None, s2=None)]
    obs = []
    for N in Ns:
        while acc[0]['n'] < N:
            for c in (0, 1):
                s = np.tile(fixed, (100, 1)) if c == 0 else NT.cbd2(rng, (100, 256))
                s0 = L.center(rng.integers(0, Q, (100, 256))); s1 = L.center(s - s0)
                x = (gamma * L.hw16(s0 ^ s1) + rng.normal(0, 2.0, (100, 256))).astype(np.float64); a = acc[c]
                if a['s'] is None: a['s'] = x.sum(0); a['s2'] = (x * x).sum(0)
                else: a['s'] += x.sum(0); a['s2'] += (x * x).sum(0)
                a['n'] += 100
        n0 = acc[0]['n']; m0 = acc[0]['s'] / n0; m1 = acc[1]['s'] / n0
        v0 = (acc[0]['s2'] / n0 - m0 ** 2) * n0 / (n0 - 1); v1 = (acc[1]['s2'] / n0 - m1 ** 2) * n0 / (n0 - 1)
        obs.append(float(np.abs((m0 - m1) / np.sqrt(v0 / n0 + v1 / n0)).max()))
    pr = predicted_t(gamma, 2.0, Ns)
    first = next((N for N, o in zip(Ns, obs) if o > 4.5), None)
    rows_g.append([gamma, pr[-1][1], obs[-1], first])
    print('gamma', gamma, 'pred@20000', pr[-1][1], 'obs@20000', obs[-1], 'first N above 4.5', first)
with open('../data/e9_gamma_sensitivity.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['gamma', 'pred_max_t_20000', 'obs_max_t_20000', 'first_N_above_4.5']); w.writerows(rows_g)
