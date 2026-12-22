import math
from src.core import prefix, score

def density(cp, kernel, history):
    # One normalized discrete Gaussian per observation, plus a uniform prior.
    counts = cp.zeros((5,255), dtype=cp.int32)
    cp.add.at(counts, (cp.arange(5)[:,None], history.T), 1)
    return ((counts[:,:,None]*kernel).sum(axis=1) + 1/255)/(len(history)+1)

def run(cp, h, cfg, seed, budget, update=None):
    stats = prefix(cp, h)
    rng = cp.random.RandomState(seed)
    grid = cp.arange(255, dtype=cp.float64)
    dist = grid[:,None]-grid[None,:]
    kernel = cp.exp((dist*dist)*(-0.5/cfg["sigma"]**2))
    kernel /= kernel.sum(axis=1, keepdims=True)
    cuts = cp.empty((budget,5), dtype=cp.int64)
    values = cp.empty(budget)
    axes = cp.arange(5)
    for n in range(budget):
        if n < cfg["startup"]:
            t = cp.sort(rng.randint(0,255,size=5,dtype=cp.int64))
        else:
            order = cp.argsort(-values[:n])
            k = max(1, min(n-1, math.ceil(cfg["gamma"]*n)))
            good = density(cp, kernel, cuts[order[:k]])
            bad = density(cp, kernel, cuts[order[k:]])
            cdf = good.cumsum(axis=1)
            cdf[:,-1] = 1.
            u = rng.random_sample((cfg["candidates"],5,1))
            candidates = (u >= cdf[None,:,:]).sum(axis=2)
            ratio = (good[axes,candidates]/bad[axes,candidates]).prod(axis=1)
            # Score raw draws under product marginals, then enforce ordering.
            t = cp.sort(candidates[ratio.argmax().reshape(1)].reshape(5))
        cuts[n] = t
        values[n] = score(cp, stats, t)
        if update is not None:
            update(n+1, cuts[:n+1], values[:n+1])
    best = values.argmax().reshape(1)
    return cuts[best].reshape(5), values[best].reshape(()), cuts, values
