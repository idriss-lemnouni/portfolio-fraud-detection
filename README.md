# Financial Transaction Fraud Detection

## Project overview

Build a rare-event card fraud benchmark with an explicit manual review budget.

## Business problem and objectives

A review queue needs high-value alerts and transparent trade-offs between ranked screening and production threshold behavior. The evaluation defines a simple reference, a fixed protocol and output a reader can inspect and reproduce.

## Dataset

OpenML 1597, the anonymized ULB/Worldline credit card fraud benchmark. The pinned version contains 284,807 transaction rows before duplicate removal.

## Data source and license

The OpenML metadata marks the source Public. Cite the ULB Machine Learning Group and Worldline. Aggregate outputs are reported without transaction records or inferred identities.

- [OpenML creditcard dataset 1597](https://www.openml.org/d/1597)
- [OpenML research terms](https://www.openml.org/terms)
- [ULB/Worldline original distribution](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Architecture and technologies

Verified data snapshot → prepared observations → baseline and evaluation → aggregate outputs → offline interactive dashboard.

Python, scikit-learn, Machine Learning, Finance, Jupyter, JavaScript. The input URLs and content hashes are in [the source manifest](data/source-manifest.json). The [analysis notebook](notebooks/analysis.ipynb) independently reopens the verified inputs and displays the measured results.

## Exploratory analysis, models and evaluation

Deduplicate input rows and hold concurrent timestamps together in ordered train, calibration and test splits. Compare weighted logistic regression, histogram boosting and an unsupervised Isolation Forest. Evaluate average precision, a 0.3% ranked review queue and a threshold fixed from validation.

## Results

Boosting had average precision 0.793 against 0.743 for logistic regression. At the same 170-review budget the two methods found 60 and 62 frauds respectively. The fixed boosting threshold generated 176 alerts and detected 60 test frauds.

Detailed values are stored in [metrics.json](reports/metrics.json).

## Visualizations

![Budgeted detection](reports/figures/budgeted-detection.png)

![Fixed threshold drift](reports/figures/fixed-threshold-drift.png)

![Fraud pr](reports/figures/fraud-pr.png)

![Fraud score distributions](reports/figures/fraud-score-distributions.png)

![Fraud support by hour](reports/figures/fraud-support-by-hour.png)

![Transaction amount](reports/figures/transaction-amount.png)

## Installation and reproducibility

Use Python 3.13 in a virtual environment and run the following commands from the project root. The first run downloads the pinned data over HTTPS and verifies SHA-256. Subsequent runs reuse verified files from `data/raw/`.

```powershell
python -m venv .venv
. .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python study.py
python -m pytest -q
python project_dashboard.py
python -c "import nbformat; from nbclient import NotebookClient; NotebookClient(nbformat.read('notebooks/analysis.ipynb', as_version=4), kernel_name='python3', timeout=180).execute()"
```

## Application demo

Open [the dashboard](dashboard.html) in a browser. Use the metric and available group controls to inspect evaluation results, expand the table for individual aggregates and download the selection as CSV.

![Dashboard in Microsoft Edge](reports/figures/dashboard.png)

## Limitations

The benchmark covers a short historical period. Anonymous features limit explanatory and fairness analysis. The realized future workload can vary at a fixed threshold.

## Future improvements

Measure month-to-month threshold drift and test review value with a time-dependent cost matrix.
