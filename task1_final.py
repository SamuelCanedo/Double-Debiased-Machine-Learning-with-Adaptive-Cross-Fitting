# task1_final.py

"""
Double/Debiased Machine Learning  Term Paper Simulations
Task 1: PLIV Monte Carlo
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import norm
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.utils.parallel import Parallel, delayed
from tqdm import tqdm

import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')

# ---------- 0. Setup ----------
np.random.seed(2026)
sns.set_style("whitegrid")

# ---------- 1. Data Generating Processes ----------
def generate_pliv_data(N, p=100, design='sparse_linear',
                       instr_strength='strong', theta0=1.0):
    # Covariance matrix
    rho_mat = 0.5 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    X = np.random.multivariate_normal(np.zeros(p), rho_mat, size=N)

    if design == 'sparse_linear':
        s = 5
        beta_g = np.random.uniform(-1, 1, s)
        beta_g = beta_g / np.sqrt(np.sum(beta_g**2)) * 2
        beta_m = np.random.uniform(-1, 1, s)
        beta_m = beta_m / np.sqrt(np.sum(beta_m**2)) * 2
        g0 = X[:, :s] @ beta_g
        m0 = X[:, :s] @ beta_m
    elif design == 'additive_nonlinear':
        def f1(x): return np.sin(np.pi * x)
        def f2(x): return np.cos(np.pi * x)
        def f3(x): return x**2 - 1
        def f4(x): return (x - 0.5)**2
        def f5(x): return np.exp(x) / (1 + np.exp(x))
        flist = [f1, f2, f3, f4, f5]
        g0 = np.sum([flist[j](X[:, j]) for j in range(5)], axis=0)
        m0 = np.sum([flist[4-j](X[:, j]) for j in range(5)], axis=0)
        g0 -= g0.mean()
        m0 -= m0.mean()
    elif design == 'dense_nonlinear':
        g0 = np.sin(np.pi * X[:, 0] * X[:, 1]) + (X[:, 2] - 0.5)**2
        m0 = np.sin(np.pi * X[:, 1] * X[:, 2]) + (X[:, 3] - 0.5)**2

    # Instrument Z
    eps = np.random.normal(0, 1, N)
    Z = m0 + eps

    # Correlated errors (endogeneity)
    rho = 0.6
    cov_err = np.array([[1, rho], [rho, 1]])
    err = np.random.multivariate_normal([0, 0], cov_err, size=N)
    U = err[:, 0]
    V = err[:, 1]

    if instr_strength == 'strong':
        D = Z + V          # first‑stage coefficient = 1
    else:
        D = 0.5 * Z + V    # moderate instrument

    Y = D * theta0 + g0 + U
    return {'Y': Y, 'D': D, 'Z': Z, 'X': X, 'g0': g0, 'm0': m0, 'true_theta': theta0}

def generate_plr_data(N, p=100, theta0=1.0):
    rho_mat = 0.5 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    X = np.random.multivariate_normal(np.zeros(p), rho_mat, size=N)
    g0 = np.sin(np.pi * X[:, 0] * X[:, 1]) + (X[:, 2] - 0.5)**2
    m0 = np.sin(np.pi * X[:, 1] * X[:, 2]) + (X[:, 3] - 0.5)**2
    V = np.random.normal(0, 1, N)
    D = m0 + V
    U = np.random.normal(0, 1, N)
    Y = D * theta0 + g0 + U
    return {'Y': Y, 'D': D, 'X': X, 'g0': g0, 'm0': m0, 'true_theta': theta0}

# ---------- 2. ML wrappers and DML Estimators ----------
def fit_ml(Y, X, method='lasso'):
    # Optimization of the wrappers to garantee o_P(N^{-1/4}
    N_samples = X.shape[0]

    if method == 'lasso':
        model = LassoCV(cv=5, max_iter=50000, selection='random', random_state=2026)
        model.fit(X, Y)
        return lambda newX: model.predict(newX)

    elif method == 'xgboost':
        model = xgb.XGBRegressor(
            n_estimators=100, 
            max_depth=4, 
            learning_rate=0.08,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method='hist',
            device='cpu',
            n_jobs=1,
            verbosity=0, 
            objective='reg:squarederror',
            random_state=2026    
        )
        model.fit(X, Y)
        return lambda newX: model.predict(newX)
    
    elif method == 'rf':
        computed_max_depth = int(np.floor(4 * np.log10(N_samples)))

        model = RandomForestRegressor(
            n_estimators=250,
            max_depth=max(3, computed_max_depth),
            min_samples_leaf=max(2, int(N_samples * 0.005)),
            max_features='sqrt',
            n_jobs=1,
            random_state=2026
        )
        model.fit(X, Y)
        return lambda newX: model.predict(newX)
    
    else: 
        raise ValueError('Unknown method')


## Fix of the Neyman Orthogonality, the psi calculation and U calculation are wron by the theory specifications
def dml_pliv_fixedK(Y, D, Z, X, K, ml_method):
    """DML PL-IV standard estimator with fix K for Task 1"""
    n = len(Y)
    kf = KFold(n_splits=K, shuffle=True, random_state=2026)
    g_hat, m_hat, r_hat = np.empty(n), np.empty(n), np.empty(n)

    for train_idx, test_idx in kf.split(X):
        pred_g = fit_ml(Y[train_idx], X[train_idx], method=ml_method)
        g_hat[test_idx] = pred_g(X[test_idx])
        pred_m = fit_ml(Z[train_idx], X[train_idx], method=ml_method)
        m_hat[test_idx] = pred_m(X[test_idx])
        pred_r = fit_ml(D[train_idx], X[train_idx], method=ml_method)
        r_hat[test_idx] = pred_r(X[test_idx])

    Y_res, Z_res, D_res = Y - g_hat, Z - m_hat, D - r_hat
    theta = np.sum(Z_res * Y_res) / np.sum(Z_res * D_res)
    
    psi = (Y_res - D_res * theta) * Z_res
    J = np.mean(Z_res * D_res)
    se = np.sqrt(np.mean(psi**2) / (J**2) / n)

    # Estimador Naive integrado de control (Sin Cross-Fitting)
    p_g = fit_ml(Y, X, method=ml_method)
    p_m = fit_ml(Z, X, method=ml_method)
    p_r = fit_ml(D, X, method=ml_method)
    Y_n, Z_n, D_n = Y - p_g(X), Z - p_m(X), D - p_r(X)
    theta_naive = np.sum(Z_n * Y_n) / np.sum(Z_n * D_n)
    psi_n = (Y_n - D_n * theta_naive) * Z_n
    se_naive = np.sqrt(np.mean(psi_n**2) / (np.mean(Z_n * D_n)**2) / n)

    return {'theta_dml': theta, 'se_dml': se, 'naive': {'theta': theta_naive, 'se': se_naive}}

def oracle_pliv(Y, D, Z, g0, m0):
    V_true = Z - m0
    U_true = Y - g0
    theta = np.sum(V_true * U_true) / np.sum(V_true * D)
    psi = (Y - D * theta - g0) * V_true
    J = np.mean(V_true * D)
    se = np.sqrt(np.mean(psi**2) / (J**2) / len(Y))
    return {'theta': theta, 'se': se}

# ---------- 3. Task 1: PL‑IV Monte Carlo ----------
# Monte Carlo section
def run_single_rep_task1(r, N, p, design, instr, ml_method, K, base_seed=2026):
    # Executes the replica of Monte Carlo assuring the isolation of the randomness by unique seeds by subprocesses
    unique_seed = base_seed + r
    np.random.seed(unique_seed)

    # Generation and estimation with the functions of NO
    dat = generate_pliv_data(N, p, design, instr, theta0=1.0)
    dml = dml_pliv_fixedK(dat['Y'], dat['D'], dat['Z'], dat['X'], K, ml_method)
    oracle = oracle_pliv(dat['Y'], dat['D'], dat['Z'], dat['g0'], dat['m0'])

    # Dictionary with the r replica results
    return {
        'dml_theta': dml['theta_dml'],
        'dml_se': dml['se_dml'],
        'naive_theta': dml['naive']['theta'],
        'naive_se': dml['naive']['se'],
        'oracle_theta': oracle['theta'],
        'oracle_se': oracle['se']
    }

# Execution
if __name__ == '__main__':
    print('Starting the simulation engine for the Monte Carlo (Task1)...')
    
    designs = ['sparse_linear', 'additive_nonlinear', 'dense_nonlinear']
    instr_list = ['strong', 'moderate']
    methods = ['lasso', 'xgboost', 'rf']
    Ns = [500, 1000, 2000]
    R = 200   # small for test; set to 200 for final
    K_folds = 5
    p_features = 100

    task1_summaries = []
    target_distribution_data = None

    for N in Ns:
        for design in designs:
            for instr in instr_list:
                for method in methods:
                    print(f"  Simulating N={N}, {design}, {instr}, ML={method.upper()}")

                    # Distribute the R replocas efficiently through all the available CPU nodes
                    results_list = Parallel(n_jobs=-1)(
                        delayed(run_single_rep_task1)(r, N, p_features, design, instr, method, K_folds)
                        for r in tqdm(range(R), desc='Progress')
                    )

                    # Post processing and results matrix
                    df = pd.DataFrame(results_list)
                    df['cover_dml'] = ((df['dml_theta'] - 1.96 * df['dml_se'] < 1) & (df['dml_theta'] + 1.96 * df['dml_se'] > 1))
                    df['cover_naive'] = ((df['naive_theta'] - 1.96 * df['naive_se'] < 1) & (df['naive_theta'] + 1.96 * df['naive_se'] > 1))
                    df['cover_oracle'] = ((df['oracle_theta'] - 1.96 * df['oracle_se'] < 1) & (df['oracle_theta'] + 1.96 * df['oracle_se'] > 1))

                    if N == 1000 and design == 'dense_nonlinear' and instr == 'strong' and method == 'xgboost':
                        target_distribution_data = df[['dml_theta', 'oracle_theta']].copy()

                    metrics = {
                        'N': N, 'design': design, 'instr': instr, 'method': method,
                        'bias_dml': (df['dml_theta'] - 1).mean(),
                        'rmse_dml': np.sqrt(np.mean((df['dml_theta'] - 1)**2)),
                        'cover_dml': df['cover_dml'].mean(),
                        'bias_naive': (df['naive_theta'] - 1).mean(),
                        'rmse_naive': np.sqrt(np.mean((df['naive_theta'] - 1)**2)),
                        'cover_naive': df['cover_naive'].mean(),
                        'bias_oracle': (df['oracle_theta'] - 1).mean(),
                        'rmse_oracle': np.sqrt(np.mean((df['oracle_theta'] - 1)**2)),
                        'cover_oracle': df['cover_oracle'].mean()
                    }
                    task1_summaries.append(metrics)

    task1_results_df = pd.DataFrame(task1_summaries)
    task1_results_df.to_csv('task1_summary_final.csv', index=False)
    print("Task 1 summary saved.\n")

    # ---------- 4. Task 1 Figures and Tables ----------
    # Figure 1: Density of DML vs Oracle
    print("Creating Figure 1...")
    plt.figure(figsize=(8,5))
    if target_distribution_data is not None:
        sns.kdeplot(target_distribution_data['dml_theta'], fill=True, alpha=0.3, label='DML (XGBoost)')
        sns.kdeplot(target_distribution_data['oracle_theta'], fill=True, alpha=0.3, label='Oracle') 
    plt.axvline(1.0, linestyle='--', color='black')
    plt.title('Sampling Distributions: DML vs Oracle (Dense Nonlinear, Strong IV, N=1000)')
    plt.xlabel('Estimated theta')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig('figure1_density_final.png')
    plt.close()

    # Figure 2: Coverage vs N
    print("Creating Figure 2...")
    cov_df = task1_results_df[(task1_results_df['design']=='dense_nonlinear') & (task1_results_df['instr']=='strong')]
    cov_dml = cov_df[['N', 'method', 'cover_dml']].rename(columns={'cover_dml': 'cover'})
    cov_dml['Estimator'] = 'DML-' + cov_dml['method']

    naive_cover = cov_df.groupby('N')['cover_naive'].mean().reset_index()
    naive_cover['Estimator'] = 'Naive'
    naive_cover = naive_cover.rename(columns={'cover_naive': 'cover'})
    cov_plot = pd.concat([cov_dml[['N','Estimator','cover']], naive_cover], ignore_index=True)

    plt.figure(figsize=(8,5))
    for est in cov_plot['Estimator'].unique():
        sub = cov_plot[cov_plot['Estimator']==est]
        plt.plot(sub['N'], sub['cover'], marker='o', linewidth=2, label=est)
    plt.axhline(0.95, linestyle='--', color='black')
    plt.title('Coverage of 95% CI vs Sample Size (Dense Nonlinear, Strong IV)')
    plt.xlabel('Sample size N')
    plt.ylabel('Coverage probability')
    plt.ylim(0,1)
    plt.legend()
    plt.tight_layout()
    plt.savefig('figure2_coverage_final.png')
    plt.close()

    # Table 1: N=1000, strong IV
    tab1 = task1_results_df[(task1_results_df['N']==1000) & (task1_results_df['instr']=='strong')]
    tab1 = tab1[['design','method','bias_dml','rmse_dml','cover_dml']].sort_values(['design','method'])
    tab1.to_csv('table1_N1000_final.csv', index=False)
    print("Table 1 (N=1000, strong IV):")
    print(tab1.round(4), '\n')

    print("\nAll simulations finished. Outputs saved:")
    print("task1_summary_final.csv, table1_N1000_final.csv")
    print("figure1_density_final.png, figure2_coverage_final.png")