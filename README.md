# Gender & Pay in Technology — Website V3

Streamlit + Plotly dashboard for IPUMS CPS ASEC survey years 2020–2026. US only; annual wages refer to 2019–2025. No training on startup. Public deployment uses aggregate CSVs only.

## GitHub and Streamlit Community Cloud

1. Extract this folder. Copy its contents (including `.streamlit` and `.gitignore`) into a working copy of the intended GitHub repository. Do not copy V2 microdata or credentials. Review Git changes before committing; keep existing files/branches unless you intentionally replace them.
2. Push the website and approved aggregate `outputs/*.csv` to the chosen branch. No raw-data files are required on the website branch.
3. Sign into https://share.streamlit.io/ with GitHub, choose Create app → existing app, select the repository and branch, set the main file to `app.py`, and deploy. Repository admin access is needed. Use a supported Python version; Python 3.11 or 3.12 is appropriate for these dependencies.
4. Subsequent commits to the deployed branch are synced by Community Cloud. The app caches CSVs by content hash, shows a data revision, and checks the synced folder every 60 seconds during active sessions. Refresh files clears the cache. This does not fetch another branch, execute the notebook, or push local files to GitHub. The revision is a content fingerprint, not a survey date.

## Local run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Alternatively `bash Start.command` on macOS.

## Update the data after a notebook run

- Replace the notebook-exported `stats_*.csv` files in `outputs/` with tables from the same run. Use `optional_export_cell.py` after Phase 4.5 to export `stats_population.csv` (existing regression results, no retraining).
- If the microdata or cleaning rules change, generate the additional dashboard tables offline using authorized copies of the data and codebook. Keep `data_utils.py` aligned with Phase 2.

```bash
python export_dashboard.py --data /path/to/cps_clean.csv --labels /path/to/code_labels.csv --out outputs
```

- When Phase 8–9 complete, copy the approved summary outputs `model_evaluation_by_technology.csv` and `model_flip_by_field.csv` into `outputs/`. The corresponding charts appear when the data are present. No fabricated results.
- Review the output tables and stage only intended aggregate files. Commit and push to the deployed branch. For example, from a Git working copy:

```bash
git add outputs/stats_*.csv outputs/dashboard_*.csv
git diff --cached --stat
git commit -m "Update dashboard statistics"
git push
```

For new model evaluation exports, stage them by exact file name as well. If the underlying data change, do not mix old and new model or regression results. Remove stale exports if necessary. Automatic GitHub uploads from Colab are not configured in this release; they require authentication and a deliberate publish step.

## Scope and permissions

This version omits individual-level survey records, model binaries, and arbitrary microdata filters. The public explorer compares precomputed groups; it cannot recompute medians for combined filters. Technology and non-technology pooled regression controls differ, and their estimates are not strictly comparable. Age proxies experience. See https://cps.ipums.org/cps/terms.shtml and https://cps.ipums.org/cps/citation.shtml for terms and citation requirements. Only publish approved aggregate outputs; confirm course and data-use permissions. `.gitignore` is a safeguard for new untracked files, not a way to remove already tracked files or history.

The salary predictor remains a placeholder until the trained model and a suitable permitted deployment method are available. Model training and automatic notebook execution are not included.
