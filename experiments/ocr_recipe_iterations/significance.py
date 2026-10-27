"""Is freeze_bn_wise075 better than the production recipe (control), beyond noise?

1. Paired page-clustered bootstrap of the Page CER difference (candidate - control) on the
   same fold/page slots: pages are resampled (a page recurs across folds, so it is one
   cluster), 10,000 resamples, seed 42. Per manuscript and depth, and pooled over all
   manuscripts (clusters = manuscript+page).
2. Training-run noise: every variant was trained twice at depth 1 (the 1-page sweep and
   the 1-3 page ladder), so the difference between those two runs measures run-to-run noise.
"""
import csv, glob, json, random, sys
from collections import defaultdict
R = 'app/tests/logs/ft1_investigation'  # iteration 1; set_root() repoints it


def set_root(path):
    global R
    R = path
MS = ['mahavakyartha', 'dvadasha_mahavakyartha_vicara', 'moderate_layout', 'dense_layout', 'circular_layout']

def slots(variant, ms_dir, depth):
    out = {}
    for p in glob.glob(f'{R}/{variant}/{ms_dir}/fold_*/depth_{depth}/per_page.csv'):
        for r in csv.DictReader(open(p)):
            out[(r['manuscript_id'], r['fold_id'], r['page_id'])] = (float(r['page_cer_distance']), float(r['page_cer_gt_chars']))
    return out

def paired(a, b, seed_label, n=10_000):
    keys = sorted(set(a) & set(b))
    clusters = defaultdict(lambda: [0.0, 0.0])  # (manuscript, page) -> [distance difference, gt chars]
    for k in keys:
        c = clusters[(k[0], k[2])]
        c[0] += a[k][0] - b[k][0]; c[1] += a[k][1]
    ids = sorted(clusters)
    est = sum(clusters[i][0] for i in ids) / sum(clusters[i][1] for i in ids)
    rng = random.Random(f'{seed_label}:42'); samples = []
    for _ in range(n):
        pick = [ids[rng.randrange(len(ids))] for _ in ids]
        samples.append(sum(clusters[i][0] for i in pick) / sum(clusters[i][1] for i in pick))
    samples.sort()
    p = sum(s >= 0 for s in samples) / n  # one-sided: chance the candidate is not better
    return est, samples[int(0.025 * n)], samples[int(0.975 * n) - 1], p, len(keys), len(ids)

def fmt(r):
    est, lo, hi, p, k, c = r
    return f'{est:+.4f} [{lo:+.4f}, {hi:+.4f}] p={p:.4f}  ({k} slots, {c} pages)'

if __name__ == '__main__':
    print('== 1. freeze_bn_wise075 minus control, Page CER (negative = candidate better), 95% interval')
    for tag, mss, deps in (('ladder3', MS, (1, 2, 3)), ('ext24', ['dvadasha_mahavakyartha_vicara'], (1, 2, 3, 4, 8))):
        for d in deps:
            pooled_a, pooled_b = {}, {}
            for m in mss:
                a, b = slots('freeze_bn_wise075', f'{m}__{tag}', d), slots('control', f'{m}__{tag}', d)
                common = set(a) & set(b)
                if not common: continue
                pooled_a.update({k: a[k] for k in common}); pooled_b.update({k: b[k] for k in common})
                print(f'  {tag} d{d} {m[:22]:22s} {fmt(paired(a, b, f"{tag}:{d}:{m}"))}')
            if len(mss) > 1:
                print(f'  {tag} d{d} {"ALL FIVE pooled":22s} {fmt(paired(pooled_a, pooled_b, f"{tag}:{d}:all"))}')
    print('\n== 2. run-to-run noise at depth 1: second run minus first run of the SAME recipe')
    for v in ('control', 'wise075', 'freeze_bn_wise075'):
        for m in MS:
            a, b = slots(v, f'{m}__ladder3', 1), slots(v, m, 1)
            if set(a) & set(b):
                print(f'  {v:18s} {m[:22]:22s} {fmt(paired(a, b, f"noise:{v}:{m}"))}')
