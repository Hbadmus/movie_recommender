# Movie Recommender with Matrix Factorization

**Team:** Hakim Badmus, Doyin Okwesa \*

We predict missing movie ratings by splitting the rating matrix into a user matrix and a movie matrix (matrix factorization). We train it with alternating least squares (ALS), written from scratch in NumPy, and test it on MovieLens 100K.

**Best result on real data:** k = 5, lambda = 10, test RMSE = 0.9595 (movie-mean baseline: 1.0334).

## Folders

Everything is in `SVD_Final_Project/`:

```
src/            Python code
data/           MovieLens 100K train/test split (u1.base, u1.test)
docs/           reports (PDF + .tex) and saved results
figures/        plots made by the code
presentation/   final slides
```

## Setup

The code only uses numpy and matplotlib.

```
python3 -m pip install numpy matplotlib
```

The data split is already in `data/`, so there is nothing to download. For movie titles in the recommendations, add `u.item` from [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) to `data/`. Without it, movie IDs are shown instead.

## Running the code

```
cd SVD_Final_Project
python3 src/small_example.py                  # ALS worked by hand on a 3x3 matrix
python3 src/check_simulation.py               # simulation checks, saves objective.png, stress.png, sample_sizes.png
python3 src/run_real.py                       # tests 12 settings on MovieLens, saves real_grid.csv and real_residuals.csv
python3 src/recommend.py --user 1 --top 5     # top 5 picks for one user
```

The random seed is fixed, so everyone gets the same numbers.

## What each file does

- **methods.py:** the from-scratch ALS: Gaussian elimination solver, centering, initialization, the user and movie updates, RMSE. Used for the small example and the simulation.
- **fast_methods.py:** a faster batched version of the same solver for the full MovieLens data. Still our own NumPy code, not a library solver.
- **simulate.py:** builds a fake rank 3 rating matrix with noise where we know the true answer.
- **small_example.py:** runs ALS step by step on a tiny matrix and checks that the objective goes down.
- **check_simulation.py:** runs ALS on the simulated data, checks the objective never increases, compares against mean-filled SVD, and tests different amounts of missing data and matrix sizes.
- **run_real.py:** trains on `u1.base`, tests on `u1.test`, tries k in {2, 5, 10, 20} and lambda in {0.1, 1, 10}, and compares against a movie-mean baseline.
- **recommend.py:** uses the best setting (k = 5, lambda = 10) to rank movies a user hasn't rated and reports precision@N and recall@N. These numbers are exploratory, since the test split was also used to pick the setting.

## Report

The final write-up is `docs/iteration3_report.pdf` (source: `docs/iteration3_report.tex`). The iteration 2 report is `docs/iteration2_report.pdf`.

## Task list

| ID  | Task                             | Owner | Checker | Status |
|-----|----------------------------------|-------|---------|--------|
| T1  | Notation and definitions         | Hakim | Doyin   | done   |
| T2  | Assumptions                      | Doyin | Hakim   | done   |
| T3  | Q1: objective                    | Hakim | Doyin   | done   |
| T4  | Q2: solve for one user           | Hakim | Doyin   | done   |
| T5  | Q3: positive definite            | Hakim | Doyin   | done   |
| T6  | Q4: ALS never increases J        | Doyin | Hakim   | done   |
| T7  | Q5: SVD vs. missing data         | Doyin | Hakim   | done   |
| T8  | Bonus: where lambda comes from   | Doyin | Hakim   | done   |
| T9  | Algorithm as math                | Hakim | Doyin   | done   |
| T10 | Data loading and description     | Hakim | Doyin   | done   |
| T11 | Simulation check                 | Hakim | Doyin   | done   |
| T12 | Excel project plan               | Hakim | Doyin   | done   |

\* used Claude for formatting, cleaning up and debugging
