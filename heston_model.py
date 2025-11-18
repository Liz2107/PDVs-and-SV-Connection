import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from dataclasses import dataclass

np.random.seed(303)

T_days = 500           
MC = 50 
# some of these params might be really silly 
kappa = 0.01
theta = 0.00014
xi = 0.0017
rho = 0.0
nu0 = theta
mu = 0.0
h = 1.0

# PDV decay for Euler method
lambda_decay = 0.05


def simulate_heston_euler(T):
    nu = np.zeros(T+1)
    X = np.zeros(T+1)
    nu[0] = nu0

    for t in range(1, T+1):
        z1 = np.random.randn()
        z2 = np.random.randn()
        Zi = z1
        Zj = z2 if rho == 0 else rho*z1 + np.sqrt(1-rho**2)*z2

        X[t] = X[t-1] + mu*h + np.sqrt(max(nu[t-1],0))*np.sqrt(h)*Zi
        nu_t = (
            nu[t-1]
            + kappa*(theta - nu[t-1])*h
            + xi*np.sqrt(max(nu[t-1],0))*np.sqrt(h)*Zj
        )
        nu[t] = max(nu_t, 0)
    return np.diff(X), nu[1:]


def inverse_gamma_from_moments(mean, var):
    if var <= 0:
        alpha = 1e6
        beta = mean*(alpha-1)
        return alpha, beta

    alpha = 2 + (mean*mean)/var
    beta = mean*(alpha-1)
    return alpha, beta


def adf_filter(returns):
    T = len(returns)
    E_prev = theta
    Var_prev = theta**2 * 100
    alpha_prev, beta_prev = inverse_gamma_from_moments(E_prev, Var_prev)

    filtered = np.zeros(T)

    for t in range(T):
        E_prior = E_prev + kappa*(theta - E_prev)
        Var_prior = (1-kappa*h)**2 * Var_prev + xi**2 * E_prev
        alpha_prior, beta_prior = inverse_gamma_from_moments(E_prior, Var_prior)

        y = returns[t]
        alpha_post = alpha_prior + 0.5
        beta_post = beta_prior + 0.5*(y - mu*h)**2 / h

        E_post = beta_post / (alpha_post - 1)
        Var_post = (beta_post**2) / ((alpha_post - 1)**2 * (alpha_post - 2))

        filtered[t] = E_post

        E_prev, Var_prev = E_post, Var_post

    return filtered


def ewma(series, lam):
    out = np.zeros_like(series)
    s = 0.0
    for i, x in enumerate(series):
        s = (1-lam)*s + lam*x
        out[i] = s
    return out


def fit_pdv(returns, target):
    ew1 = ewma(returns, lambda_decay)
    ew2 = ewma(returns**2, lambda_decay)
    X = sm.add_constant(np.column_stack([ew1, ew2]))
    model = sm.OLS(target, X).fit()
    return model.predict(X), model.params


def r2(y, yhat):
    ss = np.sum((y - np.mean(y))**2)
    if ss == 0:
        return np.nan
    return 1 - np.sum((y - yhat)**2)/ss

r2_adf_true = []
r2_pdv_true = []
r2_pdv_adf = []
pdv_coeffs = []

sample_returns, sample_true, sample_adf, sample_pdv = None, None, None, None

for m in range(MC):
    returns, nu = simulate_heston_euler(T_days) #kinda slow
    adf = adf_filter(returns)
    pdv_pred, coeffs = fit_pdv(returns, adf)

    r2_adf_true.append(r2(nu, adf))
    r2_pdv_true.append(r2(nu, pdv_pred))
    r2_pdv_adf.append(r2(adf, pdv_pred))
    pdv_coeffs.append(coeffs)

    # potential plot 
    if m == 0:
        sample_returns = returns
        sample_true = nu
        sample_adf = adf
        sample_pdv = pdv_pred
        sample_coeffs = coeffs



plt.style.use("seaborn-v0_8")

# R^2 but idk if this is right
plt.figure(figsize=(10,6))
plt.boxplot(
    [r2_adf_true, r2_pdv_true, r2_pdv_adf],
    labels=["ADF vs True", "PDV vs True", "PDV vs ADF"]
)
plt.title("Monte Carlo R^2 Comparison")
plt.ylabel("R^2")
plt.savefig("r2_boxplots.png", dpi=150)
plt.close()

plt.figure(figsize=(12,6))
plt.plot(np.sqrt(sample_true), label="True volatility")
plt.plot(np.sqrt(sample_adf), label="ADF filtered")
plt.plot(np.sqrt(np.maximum(sample_pdv,0)), label="PDV predicted")
plt.legend()
plt.title("Volatility Trajectory (Example Path)")
plt.savefig("sample_vol_path.png", dpi=150)
plt.close()


