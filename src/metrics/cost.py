def flops(method, n=0, startup=20, candidates=24):
    # Scalar arithmetic model, excluding RNG, exp, control and scalar constants.
    prep = 256+256+2*255+1
    if method == "DP":
        return dict(prep=prep, objective=4*257**2+1, search=5*257**2, exp_calls=0)
    kernel = 4*255**2 + 255*254
    adaptive = 2*5*255*(255+254+2) + 5*254 + candidates*9
    return dict(prep=prep, objective=30*n, search=kernel+(n-startup)*adaptive,
                exp_calls=255**2)
