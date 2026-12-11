# Iteration 3: Movie Recommendation System

This project uses a student-written NumPy ALS implementation and MovieLens 100K.

## Run
From the project folder:

```bash
python3 -m pip install numpy matplotlib
python3 src/small_example.py
python3 src/check_simulation.py
python3 src/run_real.py
```

The dataset files are in `data/u1.base` and `data/u1.test`. `run_real.py` evaluates 12 ALS settings and saves `docs/real_grid.csv` and `docs/real_residuals.csv`. The faster batched elimination in `fast_methods.py` is our own NumPy implementation, not a library solver. `methods.py` contains the simpler row-by-row solver used in the worked example and simulation.

Best real-data setting: k=5, lambda=10, test RMSE=0.959524; movie-mean baseline=1.033411.

`docs/iteration3_report.tex` is the student-style Overleaf source; `docs/iteration3_report.pdf` is the compiled report.

## Top-N recommendation extension
Run `python3 src/recommend.py --user 1 --top 5`. Uses the existing ALS implementation and the previously selected k=5, lambda=10. Ranks movies not rated in training, excluding movies with no training ratings. Optional MovieLens `data/u.item` supplies titles; otherwise IDs are displayed. Precision and recall use held-out ratings >=4, averaged over users with at least one such rating. Unobserved relevance is treated as no hit; the test split was previously used for parameter selection, so results are exploratory. Ranking uses raw scores before clipping displayed ratings.
