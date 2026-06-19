# Double/Debiased Machine Learning with Adaptive Cross-Fitting

This repository contains the complete empirical replication package for the research paper: **"Double/Debiased Machine Learning with Adaptive Cross-Fitting: A Monte Carlo Study of Partially Linear IV Models and Data-Driven Fold Selection via Fold Stability Analysis"**.

The project evaluates the de-biasing properties of the Neyman-orthogonal score under high-dimensional settings using **Lasso**, **Random Forest**, and **XGBoost**, and introduces an automated selection metric for the optimal number of cross-fitting plies ($K^*$).

## Project Structure

```text
├── task1_final.py          # Monte Carlo engine for PL-IV simulation models (Task 1)
├── task2_final.py          # Adaptive K-fold selection via fold stability (Task 2)
├── requirements.txt        # System Python dependencies
└── README.md               # Setup and execution guide

Installation & Setup
Clone the repository to your local environment or high-performance computing (HPC) cluster node:

Bash
git clone [https://github.com/your-username/dml-adaptive-crossfitting.git](https://github.com/your-username/dml-adaptive-crossfitting.git)
cd dml-adaptive-crossfitting
