"""Comparison model: elastic-string kernel with logarithmic 'psychological time' (Le Coz & Bouchaud 2024, BBD2 form),
as implemented here from the published formulas (not the authors' code):
z(T) = psi log(1 + T/psi) (T, psi in months); D(z,z') = (1/pi) int_0^pi 2 cos(xi z) cos(xi z') / L(xi)^2 dxi,
L(xi) = 1 + 2(1 - cos xi)/mu^2; rho_ij = D(z_i,z_j)/sqrt(D(z_i,z_i) D(z_j,z_j))."""
import numpy as np
XI = np.linspace(0, np.pi, 801)

def kernel(T_years, psi, mu):
    z = psi * np.log1p(np.asarray(T_years) * 12 / psi)
    L2 = (1 + 2 * (1 - np.cos(XI)) / mu ** 2) ** 2
    Cz = np.cos(np.outer(z, XI))
    D = (2 / np.pi) * np.trapezoid(Cz[:, None, :] * Cz[None, :, :] / L2, XI, axis=2)
    d = np.sqrt(np.diag(D))
    return D / np.outer(d, d)
