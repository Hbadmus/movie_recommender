"""Personalized top-N recommendations using the existing ALS model."""
import argparse
import csv
import numpy as np
from run_real import load_split, ROOT
from fast_methods import als


def recommend(user, scores, seen, eligible, n=1):
    candidates = np.flatnonzero(eligible & ~seen[user])
    order = np.lexsort((candidates, -scores[user, candidates]))
    return candidates[order[:n]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--user', type=int, default=77)
    parser.add_argument('--top', type=int, default=5)
    args = parser.parse_args()
    u, i, r = load_split(ROOT / 'data/u1.base')
    ut, it, rt = load_split(ROOT / 'data/u1.test')
    nu, ni = max(u.max(), ut.max())+1, max(i.max(), it.max())+1
    if not 1 <= args.user <= nu or args.top < 1:
        parser.error(f'user must be 1–{nu} and top must be positive')
    mu = r.mean()
    U, V, _ = als(u, i, r-mu, nu, ni, 5, 10., iters=30, seed=0)
    scores = mu + U @ V.T
    seen = np.zeros((nu, ni), dtype=bool)
    seen[u, i] = True
    eligible = np.bincount(i, minlength=ni) > 0
    relevant = [set() for _ in range(nu)]
    for user, movie, rating in zip(ut, it, rt):
        if rating >= 4:
            relevant[user].add(movie)
    titles = {}
    metadata = ROOT / 'data/u.item'
    if metadata.exists():
        with metadata.open(encoding='latin-1') as f:
            for line in f:
                fields = line.split('|')
                titles[int(fields[0])] = fields[1]
    rows = []
    for user in range(nu):
        rec = recommend(user, scores, seen, eligible, args.top)
        if relevant[user]:
            hits = len(set(rec) & relevant[user])
            rows.append((user+1, hits/args.top, hits/len(relevant[user])))
    user = args.user-1
    rec = recommend(user, scores, seen, eligible, args.top)
    print(f'Top {args.top} recommendations for user {args.user}')
    print(f'Training ratings: {seen[user].sum()}')
    for rank, movie in enumerate(rec, 1):
        print(f'{rank}. {titles.get(movie+1, f"Movie ID {movie+1}")} — {np.clip(scores[user,movie],1,5):.3f} stars')
    p, recall = np.mean(np.array(rows)[:,1:], axis=0)
    print(f'Precision@{args.top}: {p:.6f}; Recall@{args.top}: {recall:.6f}; evaluated users: {len(rows)}')
    print('Relevant = held-out rating >= 4; full eligible catalog ranked; unknown relevance counted as no hit.')
    print(f'Test RMSE: {np.sqrt(np.mean((np.clip(scores[ut,it],1,5)-rt)**2)):.6f}')
    with (ROOT/'docs'/f'ranking_at_{args.top}.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['user','precision','recall']); writer.writerows(rows)
    assert not seen[user,rec].any() and eligible[rec].all()

if __name__ == '__main__':
    main()
