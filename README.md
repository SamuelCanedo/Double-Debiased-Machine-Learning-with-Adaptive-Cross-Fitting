# Double-Debiased-Machine-Learning-with-Adaptive-Cross-Fitting
A Monte Carlo Study of Partially Linear IV Models and Data-Driven Fold Selection via Fold Stability Analysis

# Double/Debiased Machine Learning (DML) with Adaptive Cross-Fitting

This repository contains the complete Monte Carlo simulation code for the paper:  
**"Double/Debiased Machine Learning with Adaptive Cross-Fitting: A Monte Carlo Study of Partially Linear IV Models and Data-Driven Fold Selection"**.

## 📁 Project Structure
├── requirements.txt # Python dependencies
├── task1_final.py # Task 1: PL-IV Monte Carlo simulations (fixed K=5)
├── task_2.py # Task 2: Adaptive K-fold selection (Kmax=10)
└── README.md # This file

text

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.8 or higher
- Pip (or Conda)

### 2. Clone the Repository
```bash
git clone <your-repo-url>
cd <your-repo-folder>
3. Install Dependencies
Run the following command to install all required packages:

bash
pip install -r requirements.txt
4. ⚠️ Important: Fix the Import Dependency
task_2.py imports the data generation function (generate_pliv_data) from a module named dml_simulations. This function is actually defined inside task1_final.py.

To avoid an ImportError, choose one of the following options:

Option A (Recommended): Rename or copy task1_final.py to dml_simulations.py

bash
cp task1_final.py dml_simulations.py   # Linux/Mac
copy task1_final.py dml_simulations.py  # Windows
Option B: Update the import in task_2.py (line 16). Change:

python
from dml_simulations import generate_pliv_data
to:

python
from task1_final import generate_pliv_data
🔬 Running the Simulations
Task 1: PL-IV Monte Carlo (Fixed K=5)
This generates the main results for the partially linear IV model under various designs and instrument strengths.

bash
python task1_final.py
Outputs saved:

task1_summary_final.csv – Full metrics for all N, designs, and learners.

table1_N1000_final.csv – Table 1 summary for N=1000 (strong instrument).

figure1_density_final.png – KDE plot: DML vs Oracle (Figure 1).

figure2_coverage_final.png – Coverage probability vs Sample size (Figure 2).

Note: The script runs R=200 replications by default (adjustable inside the if __name__ == '__main__' block).

Task 2: Adaptive K-Fold Selection
This evaluates the proposed fold-stability criterion to select the optimal number of folds K*.

bash
python task_2.py
Outputs saved:

table2_adaptiveK.csv – Table 2: Bias, RMSE, and Coverage for adaptive, K=2, and K=5.

figure3_mse_vs_K_2.png – MSE profile vs K for Lasso, XGBoost, and Random Forest (Figure 3).

Note: Task 2 runs R=100 replications by default. You can increase R2 inside the script for final results.

📊 Visualizing the Results
The .csv files and .png images are saved directly in the working directory. You can open them with any spreadsheet viewer or image editor to replicate the figures from the paper.

🛠️ Dependencies Summary
numpy, pandas – Data handling.

scikit-learn – LassoCV, RandomForest, KFold.

xgboost – Gradient Boosting (ensure device is set to 'cpu' if you don't have a GPU).

matplotlib, seaborn – Plotting.

tqdm, joblib – Parallel processing and progress bars.

📝 Citation
If you use this code for your own research, please cite the corresponding paper (add citation details here).
