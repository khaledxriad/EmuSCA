"""Analytical Cortex-M4 cycle model (revised). Scope: the operations of decapsulation that process the long-term secret,
i.e. the base multiplication of the stored secret with the public operand and the inverse NTT of the product.
The forward NTT of the public ciphertext operand is reported separately (it is not protected, and it is not duplicated by masking).
Parameters: R = cycles for one 32-bit random word, f = scale of the compute kernels (f < 1 models optimized, packed assembly)."""
import csv, itertools
LD = 2; ST = 2; ALU = 1; MUL = 1
FQMUL = 5                                   # smulbb, mul, sxth, mls/smlabb, asr
BARRETT = 5
def model(R=40.0, f=1.0):
    BF_F = 3 * LD + FQMUL + 2 * ALU + 2 * ST                 # forward butterfly: 17
    BF_I = 3 * LD + ALU + BARRETT + ALU + FQMUL + 2 * ST     # inverse butterfly: 22
    NTT = 896 * BF_F * f                                     # public forward transform
    INTT = (896 * BF_I + 256 * (LD + FQMUL + ST)) * f        # 19,712 + final scaling 2,304
    BM = (4 * LD + 5 * FQMUL + 3 * ALU + 2 * ST); BASEMUL = 128 * BM * f
    SPLIT = 256 * (R / 2 + LD + 3 * ALU + 2 * ST); RECOMB = 256 * (2 * LD + 2 * ALU + ST)
    def perm(n, w):  return 0.0 if w <= 1 else (n / w) * (w - 1) * (R / 4 + 2 * LD + 2 * ST)
    def indir(n, w): return 0.0 if w <= 1 else n * 3.0
    base = BASEMUL + INTT
    cfg = {}
    cfg[('unprotected', 1)] = base
    for w in (2, 4, 8, 16):
        cfg[('shuffled', w)] = base + perm(896, w) + perm(128, w) + indir(896, w) + indir(128, w)
    cfg[('masked', 1)] = 2 * base + SPLIT + RECOMB
    for w in (2, 4, 8):
        pe = perm(896, w) + perm(128, w); ind = indir(896, w) + indir(128, w)
        cfg[('masked+shuffled (shared permutation)', w)] = 2 * base + SPLIT + RECOMB + pe + 2 * ind
        cfg[('masked+shuffled (independent permutations)', w)] = 2 * base + SPLIT + RECOMB + 2 * pe + 2 * ind
    return cfg, base, NTT
if __name__ == '__main__':
    cfg, base, NTT = model()
    print('secret-path baseline', base, 'forward NTT of the public operand', NTT)
    with open('../data/e6_cost.csv', 'w', newline='') as fo:
        wr = csv.writer(fo); wr.writerow(['config', 'w', 'cycles', 'overhead', 'overhead_incl_public_ntt'])
        for (name, w), c in cfg.items():
            wr.writerow([name, w, round(c), round(c / base, 3), round((c + NTT) / (base + NTT), 3)]); print(name, w, round(c), round(c / base, 3), round((c + NTT) / (base + NTT), 3))
    with open('../data/e6b_cost_sensitivity.csv', 'w', newline='') as fo:
        wr = csv.writer(fo); wr.writerow(['R', 'f', 'config', 'w', 'overhead'])
        for R, f in itertools.product((10, 40, 100, 200), (1.0, 0.6)):
            cfg, base, NTT = model(R, f)
            for (name, w), c in cfg.items(): wr.writerow([R, f, name, w, round(c / base, 3)])
