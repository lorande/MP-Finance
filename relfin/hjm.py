"""Zero rates to forwards: f_i = (T_{i+1} y_{i+1} - T_i y_i)/(T_{i+1} - T_i); Sigma_f = J Sigma_z J^T.
The no-arbitrage drift a_Q(T) = 1/2 d/dT (T^2 sigma_T^2) does not depend on the bridge."""
import numpy as np

def jacobian(T):
    T = np.asarray(T, float); n = len(T)
    J = np.zeros((n - 1, n))
    for i in range(n - 1):
        J[i, i + 1] = T[i + 1] / (T[i + 1] - T[i]); J[i, i] = -T[i] / (T[i + 1] - T[i])
    return J

def forward_vols(cov_z, T):
    J = jacobian(T)
    return np.sqrt(np.diag(J @ cov_z @ J.T))

def bridge_forward_vols(sig_z, K, T):
    return forward_vols(np.outer(sig_z, sig_z) * K, T)

def one_factor_forward_vols(sig_z, T):
    return forward_vols(np.outer(sig_z, sig_z), T)
