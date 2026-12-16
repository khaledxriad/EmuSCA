import numpy as np
import lbsca as L
Q=L.Q

def brv7(k): return int('{:07b}'.format(k)[::-1],2)
def zetas_mont():
    z=[int(L.center((pow(17,brv7(k),Q)*65536)%Q)) for k in range(128)]
    return np.array(z,dtype=np.int64)
ZET=zetas_mont()

def layer_orders():
    """Butterfly index lists (top index ja, zeta index) for the 7 layers, in reference-code order."""
    layers=[]; k=1
    ln=128
    while ln>=2:
        ja=[];zk=[]
        for start in range(0,256,2*ln):
            zeta_idx=k; k+=1
            for j in range(start,start+ln):
                ja.append(j); zk.append(zeta_idx)
        layers.append((ln,np.array(ja),np.array(zk)))
        ln>>=1
    return layers
LAYERS=layer_orders()

def ntt_leak(r, noise_sigma, rng, shuffle_w=1):
    """r: (N,256) signed coefficients. Returns leakage array (N, 896*5) float32 in execution order.
    5 points per butterfly: HW16(b), HW32(zeta*b), HW16(t), HW16(a-t), HW16(a+t)."""
    r=r.astype(np.int64).copy(); N=r.shape[0]; chunks=[]; per_layer=[]
    for ln,ja,zk in LAYERS:
        a=r[:,ja]; b=r[:,ja+ln]
        z=ZET[zk][None,:]
        p=z*b; t,_=L.mont_reduce(p)
        lo=a-t; hi=a+t
        r[:,ja+ln]=lo; r[:,ja]=hi
        lk=np.stack([L.hw16(b),L.hw32(p),L.hw16(t),L.hw16(lo),L.hw16(hi)],axis=-1).astype(np.float32) # (N,128,5)
        if shuffle_w>1:
            g=128//shuffle_w
            perm=np.argsort(rng.random((N,g,shuffle_w)),axis=2)
            idx=(np.arange(g)[None,:,None]*shuffle_w+perm).reshape(N,128)
            lk=np.take_along_axis(lk,idx[:,:,None],axis=1)
        chunks.append(lk.reshape(N,-1))
    out=np.concatenate(chunks,axis=1)
    return out+rng.normal(0,noise_sigma,out.shape).astype(np.float32)

def cbd2(rng,shape):
    a=rng.integers(0,2,shape+(4,)).astype(np.int64)
    return a[...,0]+a[...,1]-a[...,2]-a[...,3]

# ---------------- inverse transform and base multiplication (added in the revision) ----------------
BARRETT_V = 20159
def barrett(a):
    a = np.asarray(a, dtype=np.int64)
    t = ((a * BARRETT_V + (1 << 25)) >> 26) * Q
    return a - t
def zeta_pair(i): return int(L.center(pow(17, 2 * brv7(i) + 1, Q)))

def intt_layers():
    """Gentleman-Sande layers of the reference inverse NTT: len = 2, 4, ..., 128, zeta index k = 127 downwards."""
    layers = []; k = 127; ln = 2
    while ln <= 128:
        ja = []; zk = []
        for start in range(0, 256, 2 * ln):
            z = k; k -= 1
            for j in range(start, start + ln): ja.append(j); zk.append(z)
        layers.append((ln, np.array(ja), np.array(zk))); ln <<= 1
    return layers
ILAYERS = intt_layers()

def basemul_pairs(sh, uh):
    """Product of two NTT-domain polynomials, pair by pair (plain modular arithmetic, centered output). Arrays (N,256)."""
    out = np.zeros_like(sh)
    for i in range(128):
        z = zeta_pair(i)
        a0, a1 = sh[:, 2 * i], sh[:, 2 * i + 1]; b0, b1 = uh[:, 2 * i], uh[:, 2 * i + 1]
        out[:, 2 * i] = L.center(a0 * b0 + L.center(a1 * b1) * z)
        out[:, 2 * i + 1] = L.center(a0 * b1 + a1 * b0)
    return out

def ntt_plain(r):
    """Forward NTT of (N,256) signed coefficients, returned as centered residues (no leakage)."""
    r = r.astype(np.int64).copy()
    for ln, ja, zk in LAYERS:
        a = r[:, ja]; b = r[:, ja + ln]; t, _ = L.mont_reduce(ZET[zk][None, :] * b)
        r[:, ja + ln] = a - t; r[:, ja] = a + t
    return L.center(r)

def intt_leak(r, noise_sigma, rng, shuffle_w=1):
    """Leakage of the reference inverse NTT of (N,256) residues. Five samples per butterfly
    (HW16 b, HW16 reduced sum, HW16 difference, HW32 zeta*difference, HW16 result) in execution order,
    followed by 2 samples per coefficient for the final scaling by 1441 (not shuffled)."""
    r = r.astype(np.int64).copy(); N = r.shape[0]; chunks = []
    for ln, ja, zk in ILAYERS:
        a = r[:, ja]; b = r[:, ja + ln]; z = ZET[zk][None, :]
        sm = barrett(a + b); df = b - a; p = z * df; res, _ = L.mont_reduce(p)
        r[:, ja] = sm; r[:, ja + ln] = res
        lk = np.stack([L.hw16(b), L.hw16(sm), L.hw16(df), L.hw32(p), L.hw16(res)], axis=-1).astype(np.float32)
        if shuffle_w > 1:
            g = 128 // shuffle_w
            perm = np.argsort(rng.random((N, g, shuffle_w)), axis=2)
            idx = (np.arange(g)[None, :, None] * shuffle_w + perm).reshape(N, 128)
            lk = np.take_along_axis(lk, idx[:, :, None], axis=1)
        chunks.append(lk.reshape(N, -1))
    p = r * 1441; res, _ = L.mont_reduce(p)
    chunks.append(np.stack([L.hw32(p), L.hw16(res)], axis=-1).reshape(N, -1).astype(np.float32))
    out = np.concatenate(chunks, axis=1)
    return out + rng.normal(0, noise_sigma, out.shape).astype(np.float32), L.center(res)
