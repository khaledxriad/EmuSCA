import numpy as np
def pav(y):
    """Isotonic (non-decreasing) regression by pool-adjacent-violators."""
    y = list(map(float, y)); w = [1.0] * len(y); out = []
    for yi, wi in zip(y, w):
        out.append([yi, wi])
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            a = out.pop(); b = out.pop(); tw = a[1] + b[1]; out.append([(a[0] * a[1] + b[0] * b[1]) / tw, tw])
    res = []
    for v, wt in out: res += [v] * int(round(wt))
    return np.array(res)
def mtd(grid, sr, thr=0.9):
    """Smallest N at which the monotone success curve reaches thr (log-linear interpolation); inf if never."""
    sr = pav(sr); grid = np.asarray(grid, float)
    for i in range(len(grid)):
        if sr[i] >= thr:
            if i == 0: return grid[0]
            x0, x1 = np.log(grid[i - 1]), np.log(grid[i]); y0, y1 = sr[i - 1], sr[i]
            return float(grid[i]) if y1 == y0 else float(np.exp(x0 + (thr - y0) * (x1 - x0) / (y1 - y0)))
    return float('inf')
def mtd_ci(grid, outcomes, thr=0.9, B=1000, seed=0):
    """outcomes: (trials, G) booleans. Returns (point, lo, hi) with a 95% percentile bootstrap over trials."""
    o = np.asarray(outcomes, float); T = o.shape[0]; rng = np.random.default_rng(seed)
    point = mtd(grid, o.mean(0), thr); vals = []
    for _ in range(B):
        idx = rng.integers(0, T, T); vals.append(mtd(grid, o[idx].mean(0), thr))
    vals = np.array(vals); lo, hi = np.percentile(vals, [2.5, 97.5], method='nearest')
    return point, float(lo), float(hi)
def ratio_ci(grid, num, den, thr=0.9, B=1000, seed=1):
    """Ratio of two MTDs from outcome matrices of equal trial count, bootstrapped jointly over trials (pairs are independent runs; resampled separately)."""
    n = np.asarray(num, float); d = np.asarray(den, float); rng = np.random.default_rng(seed); vals = []
    gn, gd = grid
    for _ in range(B):
        a = mtd(gn, n[rng.integers(0, n.shape[0], n.shape[0])].mean(0), thr); b = mtd(gd, d[rng.integers(0, d.shape[0], d.shape[0])].mean(0), thr)
        vals.append(a / b)
    vals = np.array(vals); return tuple(np.percentile(vals, [2.5, 97.5], method='nearest'))
def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h
