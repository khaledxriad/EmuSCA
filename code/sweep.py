"""Revision experiments: fine checkpoint grids, many trials, strict and sign-tolerant success recorded together.
Usage: python3 sweep.py <experiment> [trials]
Experiments: unprot | shuf2 | shuf8 | mask | mask16 | maskshuf_shared | maskshuf_indep
Raw per-trial outcomes are stored in ../data/raw/<name>.npz; summaries are produced by summarize.py."""
import sys, time, numpy as np
import lbsca as L, engine as E
Q = L.Q
T3 = L.hw_tables()
MS = None
def second_order():
    global MS
    if MS is None: MS = [L.second_order_table(j)[0] for j in (1, 2, 3)]
    return MS

def geom(lo, hi, r=1.15, extra=()):
    g = []; x = float(lo)
    while x < hi: g.append(int(round(x))); x *= r
    g.append(int(hi)); return sorted(set(g) | {int(e) for e in extra if e <= hi})
ROUND = [1, 2, 3, 5, 8, 10, 12, 20, 30, 50, 80, 100, 120, 200, 300, 500, 800, 1000, 2000, 3000, 4000, 5000, 10000, 20000, 50000, 100000]

def outcome(res, s):
    """res: list over checkpoints of (best, rank). Returns (strict, sign-tolerant) boolean vectors."""
    st = np.array([b == s for b, _ in res]); tl = np.array([(b == s) or (b == (Q - s) % Q) for b, _ in res])
    return st, tl

def save(name, grid, **arrs):
    np.savez_compressed('../data/raw/%s.npz' % name, grid=np.array(grid), **arrs)

def leak3(s, u, beta=0.25):
    return L.hw_points(s, u, beta)[..., 1:4]

# ---------------- first order, unprotected: three-point score and single-point (result) score ----------------
def run_unprot(trials):
    cfg = {1: 200, 2: 300, 4: 600, 8: 1500, 16: 4000}
    for sg, Nmax in cfg.items():
        rng = np.random.default_rng([1001, sg]); grid = geom(2, Nmax, 1.12, ROUND); t0 = time.time()
        S3 = []; T3_ = []; S1 = []; T1 = []
        for k in range(trials):
            s = int(L.center(rng.integers(0, Q))); u = L.center(rng.integers(0, Q, Nmax)); ui = E.residx(u)
            lk = L.hw_points(np.full(Nmax, s), u) + rng.normal(0, sg, (Nmax, 4)).astype(np.float32)
            r3 = E.corr_checkpoints([lk[:, j] for j in (1, 2, 3)], [E.table_getter(T3[j], ui) for j in (1, 2, 3)], grid, s % Q)
            r1 = E.corr_checkpoints([lk[:, 3]], [E.table_getter(T3[3], ui)], grid, s % Q)
            a, b = outcome(r3, s % Q); S3.append(a); T3_.append(b)
            a, b = outcome(r1, s % Q); S1.append(a); T1.append(b)
        save('unprot_s%d' % sg, grid, strict3=np.array(S3), tol3=np.array(T3_), strict1=np.array(S1), tol1=np.array(T1), sigma=sg)
        print('unprot sigma', sg, 'trials', trials, 'time', round(time.time() - t0), flush=True)

# ---------------- first order, shuffled: fixed-slot and integrated attackers ----------------
def run_shuf(sg, trials):
    cfg = {2: {1: 300, 2: 700, 4: 1500, 8: 6000, 16: 20000}, 8: {1: 1500, 2: 5000, 4: 15000, 8: 40000}}[sg]
    for w, Nmax in cfg.items():
        rng = np.random.default_rng([2002, sg, w]); grid = geom(5, Nmax, 1.15); t0 = time.time()
        SF = []; TF = []; SI = []; TI = []
        for k in range(trials):
            s = int(L.center(rng.integers(0, Q)))
            u = L.center(rng.integers(0, Q, (Nmax, w))); sa = L.center(rng.integers(0, Q, (Nmax, w)))
            pi = rng.integers(0, w, Nmax); sa[np.arange(Nmax), pi] = s
            lk = L.hw_points(sa, u) + rng.normal(0, sg, (Nmax, w, 4)).astype(np.float32)
            ui = E.residx(u[np.arange(Nmax), pi]); g = [E.table_getter(T3[j], ui) for j in (1, 2, 3)]
            rF = E.corr_checkpoints([lk[:, 0, j] for j in (1, 2, 3)], g, grid, s % Q)
            rI = E.corr_checkpoints([lk[:, :, j].sum(1) for j in (1, 2, 3)], g, grid, s % Q)
            a, b = outcome(rF, s % Q); SF.append(a); TF.append(b)
            a, b = outcome(rI, s % Q); SI.append(a); TI.append(b)
        save('shuf_s%d_w%d' % (sg, w), grid, strictF=np.array(SF), tolF=np.array(TF), strictI=np.array(SI), tolI=np.array(TI), sigma=sg, w=w)
        print('shuf sigma', sg, 'w', w, 'trials', trials, 'time', round(time.time() - t0), flush=True)

# ---------------- second order, masked (w = 1) ----------------
def run_mask(sigmas, trials):
    cfg = {1: 4000, 2: 10000, 4: 40000, 8: 120000, 16: 150000}
    Ms = second_order()
    for sg in sigmas:
        Nmax = cfg[sg]; rng = np.random.default_rng([3003, sg]); grid = geom(5, Nmax, 1.15); t0 = time.time()
        SS = []; TT = []; S1 = []
        for k in range(trials):
            s = int(L.center(rng.integers(0, Q))); u = L.center(rng.integers(0, Q, Nmax)); ui = E.residx(u)
            s0 = L.center(rng.integers(0, Q, Nmax)); s1 = L.center(s - s0)
            l0 = leak3(s0, u) + rng.normal(0, sg, (Nmax, 3)).astype(np.float32)
            l1 = leak3(s1, u) + rng.normal(0, sg, (Nmax, 3)).astype(np.float32)
            C = ((l0 - l0.mean(0)) * (l1 - l1.mean(0))).astype(np.float32)
            r = E.corr_checkpoints([C[:, j] for j in range(3)], [E.rowtable_getter(Ms[j], ui) for j in range(3)], grid, s % Q)
            a, b = outcome(r, s % Q); SS.append(a); TT.append(b)
        save('mask_s%d' % sg, grid, strict=np.array(SS), tol=np.array(TT), sigma=sg)
        print('mask sigma', sg, 'trials', trials, 'time', round(time.time() - t0), flush=True)

# ---------------- masked and shuffled, shared or independent permutations ----------------
def run_maskshuf(mode, trials, sg=2.0):
    Ms = second_order()
    cfg = {'shared': {2: 12000, 4: 30000, 8: 80000}, 'indep': {2: 15000, 4: 40000, 8: 100000}}[mode]
    for w, Nmax in cfg.items():
        rng = np.random.default_rng([3303, w, 1 if mode == 'shared' else 2]); grid = geom(20, Nmax, 1.18); t0 = time.time()
        SF = []; TF = []; SI = []; TI = []; ar = np.arange(Nmax)
        for k in range(trials):
            s = int(L.center(rng.integers(0, Q)))
            pi0 = rng.integers(0, w, Nmax); pi1 = pi0 if mode == 'shared' else rng.integers(0, w, Nmax)
            ut = L.center(rng.integers(0, Q, Nmax))
            u0 = L.center(rng.integers(0, Q, (Nmax, w))); u0[ar, pi0] = ut
            if mode == 'shared': u1 = u0
            else:
                u1 = L.center(rng.integers(0, Q, (Nmax, w))); u1[ar, pi1] = ut
            s0 = L.center(rng.integers(0, Q, (Nmax, w))); s1 = L.center(rng.integers(0, Q, (Nmax, w)))
            s1[ar, pi1] = L.center(s - s0[ar, pi0])
            l0 = leak3(s0, u0) + rng.normal(0, sg, (Nmax, w, 3)).astype(np.float32)
            l1 = leak3(s1, u1) + rng.normal(0, sg, (Nmax, w, 3)).astype(np.float32)
            a0 = l0 - l0.mean((0, 1)); a1 = l1 - l1.mean((0, 1))
            ui = E.residx(ut); g = [E.rowtable_getter(Ms[j], ui) for j in range(3)]
            if mode == 'shared':
                P = a0 * a1
                PF = P[:, 0, :]; PI = P.sum(1)
            else:
                PF = a0[:, 0, :] * a1[:, 0, :]
                S0 = a0.sum(1); S1_ = a1.sum(1); PI = (S0 - S0.mean(0)) * (S1_ - S1_.mean(0))
            rI = E.corr_checkpoints([PI[:, j] for j in range(3)], g, grid, s % Q)
            a, b = outcome(rI, s % Q); SI.append(a); TI.append(b)
            if mode == 'shared':
                rF = E.corr_checkpoints([PF[:, j] for j in range(3)], g, grid, s % Q)
                a, b = outcome(rF, s % Q); SF.append(a); TF.append(b)
        extra = dict(strictF=np.array(SF), tolF=np.array(TF)) if mode == 'shared' else {}
        save('maskshuf_%s_w%d' % (mode, w), grid, strictI=np.array(SI), tolI=np.array(TI), sigma=sg, w=w, **extra)
        print('maskshuf', mode, 'w', w, 'trials', trials, 'time', round(time.time() - t0), flush=True)

if __name__ == '__main__':
    exp = sys.argv[1]; trials = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    if exp == 'unprot': run_unprot(trials)
    elif exp == 'shuf2': run_shuf(2, trials)
    elif exp == 'shuf8': run_shuf(8, trials)
    elif exp == 'mask': run_mask([1, 2, 4, 8], trials)
    elif exp == 'mask16': run_mask([16], trials)
    elif exp == 'maskshuf_shared': run_maskshuf('shared', trials)
    elif exp == 'maskshuf_indep': run_maskshuf('indep', trials)
