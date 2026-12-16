"""Fixed-versus-random leakage test of the inverse NTT (added in the revision).
The inverse transform processes the product of the stored secret and the public operand. With random public operands in both
classes the product is uniform for every unit secret and the test is blind, so the evaluator fixes the public operand
(one repeated ciphertext) and compares a fixed secret with random secrets, sigma = 2."""
import csv, time, numpy as np
import lbsca as L, ntt_emul as NT
Q = L.Q; sg = 2.0
rng = np.random.default_rng(4005)
fixed = NT.cbd2(np.random.default_rng(4004), (256,))          # the same fixed secret as the forward-transform test
uhat = L.center(rng.integers(0, Q, (1, 256)))                    # one fixed public operand (NTT domain)
sh_fixed = NT.ntt_plain(fixed[None, :])
def secret_product(c, n):
    s = np.tile(sh_fixed, (n, 1)) if c == 0 else NT.ntt_plain(NT.cbd2(rng, (n, 256)))
    return NT.basemul_pairs(s, np.tile(uhat, (n, 1)))
def gen(cfg, c, n):
    r = secret_product(c, n)
    if cfg == 'intt_unprotected': return NT.intt_leak(r, sg, rng)[0]
    if cfg == 'intt_shuffled8': return NT.intt_leak(r, sg, rng, shuffle_w=8)[0]
    r0 = L.center(rng.integers(0, Q, r.shape)); r1 = L.center(r - r0)          # masked: linear, so each share is transformed separately
    return np.concatenate([NT.intt_leak(r0, sg, rng)[0], NT.intt_leak(r1, sg, rng)[0]], axis=1)
grid = [500, 1000, 2000, 5000, 10000, 20000]; bsz = 500
rows = []; layer_rows = []
for cfg in ('intt_unprotected', 'intt_shuffled8', 'intt_masked'):
    t0 = time.time(); acc = [dict(n=0, s=None, s2=None), dict(n=0, s=None, s2=None)]
    for N in grid:
        while acc[0]['n'] < N:
            for c in (0, 1):
                x = gen(cfg, c, bsz).astype(np.float64); a = acc[c]
                if a['s'] is None: a['s'] = x.sum(0); a['s2'] = (x * x).sum(0)
                else: a['s'] += x.sum(0); a['s2'] += (x * x).sum(0)
                a['n'] += bsz
        n0 = acc[0]['n']; m0 = acc[0]['s'] / n0; m1 = acc[1]['s'] / n0
        v0 = (acc[0]['s2'] / n0 - m0 ** 2) * n0 / (n0 - 1); v1 = (acc[1]['s2'] / n0 - m1 ** 2) * n0 / (n0 - 1)
        tt = (m0 - m1) / np.sqrt(v0 / n0 + v1 / n0 + 1e-12)
        rows.append([cfg, n0, float(np.abs(tt).max())])
    pos = 0; per = 640
    for li in range(7):
        layer_rows.append([cfg, li + 1, float(np.abs(tt[pos:pos + per]).max())]); pos += per
    layer_rows.append([cfg, 'scale', float(np.abs(tt[pos:pos + 512]).max())])
    if cfg == 'intt_masked':
        layer_rows.append([cfg, 'share1', float(np.abs(tt[4992:]).max())])
    print(cfg, 'max|t| at 20000:', rows[-1][2], 'time', round(time.time() - t0), flush=True)
with open('../data/e4b_tvla_intt.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['config', 'N_per_class', 'max_abs_t']); w.writerows(rows)
with open('../data/e4b_tvla_intt_layers.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['config', 'stage', 'max_abs_t']); w.writerows(layer_rows)
