"""First-order CPA against the masked implementation (sigma = 2): the share samples carry no first-order information (Lemma 3)."""
import csv, numpy as np
import lbsca as L, engine as E
Q = L.Q; T = L.hw_tables(); sg = 2.0; trials = 100; Nmax = 20000
grid = [100, 1000, 5000, 20000]
rng = np.random.default_rng(1212)
hits = np.zeros(len(grid)); rank_mean = np.zeros(len(grid)); rho_true = []; rho_max = []
for k in range(trials):
    s = int(L.center(rng.integers(0, Q))); u = L.center(rng.integers(0, Q, Nmax)); ui = E.residx(u)
    s0 = L.center(rng.integers(0, Q, Nmax))                               # first share: uniform, independent of s
    lk = L.hw_points(s0, u) + rng.normal(0, sg, (Nmax, 4)).astype(np.float32)
    r = E.corr_checkpoints([lk[:, j] for j in (1, 2, 3)], [E.table_getter(T[j], ui) for j in (1, 2, 3)], grid, s % Q)
    for g, (b, rk) in enumerate(r):
        hits[g] += (b == s % Q) or (b == (Q - s % Q) % Q); rank_mean[g] += rk
print('success rate (up to sign) over', trials, 'secrets; chance = 2/3329 =', 2 / Q)
for g, N in enumerate(grid): print(N, hits[g] / trials, 'mean rank of the correct hypothesis', rank_mean[g] / trials)
with open('../data/e10_firstorder_masked.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['N', 'SR_signtol', 'mean_rank_correct', 'trials']); [w.writerow([N, hits[g] / trials, rank_mean[g] / trials, trials]) for g, N in enumerate(grid)]
