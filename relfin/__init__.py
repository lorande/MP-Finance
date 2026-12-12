"""relfin: reproducible code for 'Modern Physics of Finance' (Relativistic Finance II: assets with maturity).

Modules
-------
data      canonical loaders for the frozen raw data (data/raw) and market registry
clock     telegraph clock A(T) and maturity coordinate zeta = 1/2 ln A
policy    policy-rate paths and the persistence tau_c of the policy direction
bridge    sech^Delta bridge kernel, fits and diagnostics
hjm       zero-to-forward Jacobian and forward volatilities
volvol    vol-of-vol estimators (weekly blocks; daily realized-quarticity corrected)
premium   survey-based term premia by market
results   results registry (results/results.json) used by the book and papers
"""
__version__ = "0.1.0"
