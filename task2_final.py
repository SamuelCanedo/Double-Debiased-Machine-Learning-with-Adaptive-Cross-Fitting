# task2_final.py

"""
Double/Debiased Machine Learning  Term Paper Simulations
Task 2: Adaptive Kfold selection
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.utils.parallel import Parallel, delayed
from tqdm import tqdm

import xgboost as xgb
import warnings
import traceback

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

#### Fix the function of dml_plr_multiK to change the cross fitting ratio 
def dml_pliv_multiK(Y, D, Z, X, ml_method, Kmax=10):
    n = len(Y)
    results = []

    # Iteration over possible values of K
    for K in range(2, Kmax + 1):

        # Exact partition and simetric K-fold without replacement
        kf = KFold(n_splits=K, shuffle=True, random_state=2026)
            
        g_hat = np.empty(n)
        m_hat = np.empty(n)
        r_hat = np.empty(n)

        # Balanced cross fitting loop 
        for train_idx, test_idx in kf.split(X):

            # Adjusting of functions N
            # Partition of Y
            pred_g = fit_ml(Y[train_idx], X[train_idx], method=ml_method)
            g_hat[test_idx] = pred_g(X[test_idx])

            # Partition of Z
            pred_m = fit_ml(Z[train_idx], X[train_idx], method=ml_method)
            m_hat[test_idx] = pred_m(X[test_idx])

            # Partition of D
            pred_r = fit_ml(D[train_idx], X[train_idx], method=ml_method)
            r_hat[test_idx] = pred_r(X[test_idx])

        # Orthogonal residuals
        Y_hat = Y - g_hat
        Z_hat = Z - m_hat
        D_hat = D - r_hat

        # Estimator PL-IV DML
        theta = np.sum(Z_hat * Y_hat) / np.sum(Z_hat * D_hat)

        # Orthogonal Neyman score and asympthotic standard error
        psi = (Y_hat - D_hat * theta) * Z_hat
        J = np.mean(Z_hat * D_hat)
        se = np.sqrt(np.mean(psi**2) / (J**2) / n)

        results.append({'K': K, 'theta': theta, 'se': se})

    res_df = pd.DataFrame(results)

    # Bias-Correction
    ref_row = res_df[res_df['K'] == Kmax].iloc[0]
    theta_ref = ref_row['theta']
    var_ref = ref_row['theta']
    var_ref = ref_row['se']**2

    # Application of an analitical correction to remove the variance 
    # E[(theta_K - theta_ref)^2] - Var(theta_K) - Var(theta_ref) = Bias^2

    raw_bias2 = (res_df['theta'] - theta_ref)**2
    variance_penalty = (res_df['se']**2 +var_ref)

    # Non negative bias
    res_df['bias2_pure'] = np.maximum(0, raw_bias2 - variance_penalty)

    # Corrected MSE as the variance of the estimator K plus its pure square bias
    res_df['mse_est'] = (res_df['se']**2 + res_df['bias2_pure'])

    # Selection of K* that minimizes the MSE free of nuisance
    best = res_df.loc[res_df['mse_est'].idxmin()]

    return {
        'all': res_df,
        'K_opt': int(best['K']),
        'theta_opt': best['theta'],
        'se_opt': best['se']
    } 

# Function to run a single simulation for a given method and K, to speed up with parallelization
def simulate_task2_single_rep(r, method, base_seed=3000):
    try:
        # Isolat teh random generator 
        np.random.seed(base_seed + r)

        # We take the strong IV or moderate from Task 1
        dat = generate_pliv_data(N=1000, p=100, design='dense_nonlinear', instr_strength='strong')
        
        # Z instrument inyection
        ada = dml_pliv_multiK(dat['Y'], dat['D'], dat['Z'], dat['X'], method, Kmax=10)

    # Extract row parameters for Table2
        fixed2 = ada['all'][ada['all']['K']==2].iloc[0]
        fixed5 = ada['all'][ada['all']['K']==5].iloc[0]

        table_row = {
            'method': method, 
            'theta_ada': ada['theta_opt'], 'se_ada':ada['se_opt'], 'K_opt': ada['K_opt'],
            'theta_K2': fixed2['theta'], 'se_K2': fixed2['se'],
            'theta_K5': fixed5['theta'], 'se_K5': fixed5['se']
        }

    # Extract the data path for Figure 3
        df_k = ada['all'][['K','theta']].copy()
        df_k['MSE'] = (df_k['theta'] - 1.0)**2
        df_k['method'] = method

        return table_row, df_k
    except Exception as e:
        print(f'\nERROR in replication {r} ({method}): {e}')
        traceback.print_exc()
        raise

# Main Execution Loop Block
if __name__ == '__main__':
    print('Starting Task 2 Processing (Debug Mode)...')
    R2 = 200

    task2_metrics = []
    mse_path = []

    for method in ['lasso', 'xgboost', 'rf']:
        print('\n' + '='*70)
        print(f'Launching {R2} Parallel Replications for the Estimator: {method.upper()}')

    # verbose=10 activates the netive joblib completion progress tracking log
        outputs = Parallel(n_jobs=-1)(
            delayed(simulate_task2_single_rep)(r, method) 
            for r in tqdm(range(R2), desc=f'{method.upper()} replications')
        )

    # Disentangle and process Table Rows
        table_rows = [out[0] for out in outputs]
        df_k_lists = [out[1] for out in outputs]

        df_metrics = pd.DataFrame(table_rows)
        metrics_summary = {
            'method': method,
            'bias_ada': (df_metrics['theta_ada'] - 1).mean(), 
            'rmse_ada': np.sqrt(np.mean((df_metrics['theta_ada'] - 1)**2)),
            'bias_K2': (df_metrics['theta_K2'] - 1).mean(), 
            'rmse_K2': np.sqrt(np.mean((df_metrics['theta_K2'] - 1)**2)),
            'bias_K5': (df_metrics['theta_K5'] - 1).mean(), 
            'rmse_K5': np.sqrt(np.mean((df_metrics['theta_K5'] - 1)**2)),
            'cover_ada': np.mean((df_metrics['theta_ada'] - 1.96 * df_metrics['se_ada'] < 1) & (df_metrics['theta_ada'] + 1.96 * df_metrics['se_ada'] > 1)),
            'cover_K2': np.mean((df_metrics['theta_K2'] - 1.96 * df_metrics['se_K2'] < 1) & (df_metrics['theta_K2'] + 1.96 * df_metrics['se_K2'] > 1)),
            'cover_K5': np.mean((df_metrics['theta_K5'] - 1.96 * df_metrics['se_K5'] < 1) & (df_metrics['theta_K5'] + 1.96 * df_metrics['se_K5'] > 1))
        }
        task2_metrics.append(metrics_summary)

    # Accumulate data paths for Figure 3
        mse_path.extend(df_k_lists)

    # Save compiled metrics table
    final_table2_df = pd.DataFrame(task2_metrics)
    final_table2_df.to_csv('table2_adaptiveK_final.csv')
    print('\n[SUCCESS] Saved table2_adaptiveK_2.csv')
    print('Table 2 Results:')
    print(final_table2_df.round(4), '\n')

    # Generate and plot Figure 3
    print("Generating Figure 3 plot surface...")
    mse_all = pd.concat(mse_path, ignore_index=True)
    avg_mse = mse_all.groupby(['K','method'])['MSE'].mean().reset_index()

    plt.figure(figsize=(8,5))
    sns.lineplot(data=avg_mse, x='K', y='MSE', hue='method', marker='o', linewidth=2)
    plt.title('MSE vs Number of Folds K (PL-IV, Dense Nonlinear, N=1000)')
    plt.ylabel('Mean Squared Error')
    plt.tight_layout()
    plt.savefig('figure3_mse_vs_K_final.png')
    plt.close()

    print("[SUCCESS] Pipeline processing complete!")