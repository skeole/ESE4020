# Do 80% prediction intervals for California district home values cover 80%?

ESE 4020 final project (University of Pennsylvania), team SpinSpen's Disciples: Shaan Keole and Benjamin Lin.

We compare 80% prediction intervals for the median house value of California census block groups ("districts").
The course baseline is linear regression on log price with intervals from out-of-fold residuals. We compare it with
linear quantile regression, gradient-boosted quantile regression and quantile regression forests, with and without
conformalized quantile regression (CQR). The paper is `paper/draft.pdf`; a copy is at `./draft.pdf`.

## Reproducing the paper

```bash
pip install -r requirements.txt
python experiments.py        # Table 1 and Figure 1 (seeds 10-14), ~40 min on 2 cores
python extensions.py         # cap, asymmetric/censoring-aware/Mondrian CQR, split conformal, region-blocked test,
                             # other confidence levels, wider grid (about 1-2 h on a 12-core desktop)
python build_paper.py        # compiles paper/draft.tex -> paper/draft.pdf
```

`python extensions.py --part {main,dropcap,split,blocked,widegrid,analyze}` runs one part; the parts write to
different files and can run in parallel. `analyze` rebuilds every table, figure and number in the text from the saved
CSVs and the per-seed caches in `results/cache/` without refitting anything. The caches (about 16 MB) are not committed,
so on a fresh clone run `--part main` once before `analyze`. Every number quoted
in the paper comes from `paper/tables/macros.tex` or `paper/tables/ext_macros.tex`, which these scripts write.

`python experiments.py --quick` is a fast smoke test on the development seed (0) with small grids.

## Files

| Path | What it is |
|---|---|
| `experiments.py` | Main comparison (Table 1, Figure 1): data, features, all six interval methods, tuning, scoring |
| `extensions.py` | Follow-up experiments (cap, asymmetric CQR, split conformal, region-blocked test, appendix) |
| `build_paper.py` | Builds the PDF (downloads the NeurIPS style file and, if needed, the Tectonic LaTeX engine) |
| `paper/` | LaTeX source, bibliography, generated tables and figures |
| `results/` | CSV outputs of `experiments.py`; `results/ext/` holds the CSV outputs of `extensions.py` |
| `california_housing_prediction_intervals.ipynb` | Baseline report notebook (split seeds 0-4, now spent) |
| `final_project.ipynb` | Earlier exploratory notebook (QRF + conformal calibration) |
| `baseline.txt` | Baseline report |

## Protocol

Split seeds 0-4 were used for the baseline report and the development seed 0 for debugging. All results in the paper
use fresh split seeds 10-14 (80/20 train/test). Tuning, residual quantiles and conformal corrections use only the
training part of each split; each test set is scored once per experiment.

## Data

`housing.csv` is the "California Housing Prices" file distributed on Kaggle
(<https://www.kaggle.com/datasets/camnugent/california-housing-prices>). It is the version prepared by Aurélien Géron
for *Hands-On Machine Learning with Scikit-Learn and TensorFlow* (O'Reilly, 2017) from the California housing data of
Pace and Barry (1997), which come from the 1990 U.S. census. Géron's copy differs from the original in two ways: 207
values of `total_bedrooms` were removed at random, and the categorical `ocean_proximity` column was added. The same
file is available from Géron's repository: <https://github.com/ageron/handson-ml/tree/master/datasets/housing>.

## Citation

If you use this code, please cite the papers listed in `paper/references.bib` for the methods it implements.
