def prefix(cp, h):
    p = h / h.sum()
    w = cp.concatenate((cp.zeros(1), p.cumsum()))
    m = cp.concatenate((cp.zeros(1), (p*cp.arange(h.size)).cumsum()))
    return w, m, m[-1]*m[-1]

def contribution(cp, q, s):
    # Mask after computing all pairs to keep operation counts fixed.
    return cp.where(q > 0, s*s / cp.where(q > 0, q, 1.), -cp.inf)

def exact(cp, h, update=None):
    w, m, base = prefix(cp, h)
    H = contribution(cp, w[None,:]-w[:,None], m[None,:]-m[:,None])
    d = H[0]
    back = []
    for _ in range(5):
        z = d[:,None] + H
        back.append(z.argmax(axis=0))
        d = z.max(axis=0)
        if update is not None:
            update(len(back)+1, boundaries(cp,back,h.size), d[-1]-base)
    return boundaries(cp,back,h.size), d[-1]-base

def boundaries(cp, back, size):
    j = cp.array([size])
    cuts = []
    for row in reversed(back):
        j = row[j]
        cuts.append(j-1)
    return cp.concatenate(cuts[::-1])

def score(cp, stats, t):
    w, m, base = stats
    b = cp.concatenate((cp.array([0]), t+1, cp.array([w.size-1])))
    value = contribution(cp, cp.diff(w[b]), cp.diff(m[b])).sum()-base
    return cp.where(cp.isfinite(value), value, -1.)

def direct(cp, h, t):
    # Independent check using class masks rather than prefix sums.
    i = cp.arange(h.size)
    labels = (i[:,None] > t).sum(axis=1)
    p = h / h.sum()
    a = (labels[None,:] == cp.arange(6)[:,None])*p
    mass = a.sum(axis=1)
    if not bool(cp.all(mass > 0)):
        raise ValueError("Kelas kosong")
    delta = (a*i).sum(axis=1)/mass - (p*i).sum()
    return float((mass*delta*delta).sum())
