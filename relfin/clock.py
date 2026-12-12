"""Telegraph clock. A(T) = T - tau_c (1 - exp(-T/tau_c)); zeta(T) = 1/2 ln A(T).
A(T) is the variance (per 2 c^2 tau_c) of the displacement of a velocity that keeps its sign
with persistence tau_c: linear-squared at the short end, diffusive (linear) at the long end."""
import numpy as np

def A(T, tau_c):
    T = np.asarray(T, float)
    return T - tau_c * (1.0 - np.exp(-T / tau_c))

def zeta(T, tau_c):
    return 0.5 * np.log(A(T, tau_c))

def zeta_dist(T, tau_c):
    """Matrix |zeta_i - zeta_j|."""
    z = zeta(T, tau_c)
    return np.abs(z[:, None] - z[None, :])

def A_avg(T, tau_c):
    """Variance clock of the AVERAGE policy rate up to T (same telegraph drift), scaled like A:
    Var(rbar_T)/(2 c^2 tau_c) = B(T)/(2 tau_c), B = 2T tau/3 - tau^2 - 2 tau^3 e^{-T/tau}/T + 2 tau^4 (1 - e^{-T/tau})/T^2.
    Short end ~ T^2/(8 tau) (A ~ T^2/(2 tau)); long end ~ T/3 (A ~ T)."""
    T = np.asarray(T, float); t = tau_c; e = np.exp(-T / t)
    B = 2 * T * t / 3 - t ** 2 - 2 * t ** 3 * e / T + 2 * t ** 4 * (1 - e) / T ** 2
    return B / (2 * t)
