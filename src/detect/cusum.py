"""One-sided CUSUM on standardised forecast residuals z = (obs - forecast) / sigma.
S_t = max(0, S_{t-1} + z_t - k); alarm when S_t > h, then S resets to 0."""
import numpy as np
import pandas as pd


def cusum_run(Z, k, h):
    """Returns (flags, scores): scores are S_t after the update and before any reset."""
    z = Z.to_numpy()
    S = np.zeros(z.shape[1])
    flags = np.zeros(z.shape, dtype=bool)
    score = np.zeros(z.shape)
    for t in range(z.shape[0]):
        zt = np.nan_to_num(z[t])
        S = np.maximum(0.0, S + zt - k)
        score[t] = S
        hit = (S > h) & ~np.isnan(z[t])
        flags[t] = hit
        S[hit] = 0.0
    return (pd.DataFrame(flags, index=Z.index, columns=Z.columns),
            pd.DataFrame(score, index=Z.index, columns=Z.columns))


def cusum_flags(Z, k, h):
    return cusum_run(Z, k, h)[0]
