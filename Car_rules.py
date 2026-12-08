# Car_rules.py - complete experiment for Sections 3.1 to 3.4
# Dataset: Bohanec (1988), UCI Car Evaluation (public dataset, id=19).
# AI-tool disclosure: the structure of this code was written with help from Claude (an AI tool
# by Anthropic), as allowed by the assignment brief. The six hand-crafted RULES below were drafted with help
# from Claude from general common-sense reasoning about cars (not tuned on any results) and were reviewed by
# the student before the first evaluation run. The Apriori search was also written with Claude's help.
#
# Install once:  python -m pip install ucimlrepo scikit-learn pandas matplotlib
import itertools
import math
from collections import Counter
 
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from ucimlrepo import fetch_ucirepo
 
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
 
SEED = 42
CLASSES = ['unacc', 'acc', 'good', 'vgood']
 
# ------------------------------------------------------------------ 1. Data and folds (3.1)
car = fetch_ucirepo(id=19)
X = car.data.features.astype(str).reset_index(drop=True)
y = car.data.targets['class'].astype(str).reset_index(drop=True)
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y))
print('Data:', X.shape, dict(y.value_counts()))
 
# ------------------------------------------------------------------ 2. Algorithm 1: hand-crafted rules (3.2)
# Hand-crafted rules: the first matching rule wins (a tuple means "any of these values").
# Fixed before the first evaluation run and not changed afterwards.
RULES = [
    ({'safety': 'low'}, 'unacc'),                                   # unsafe cars are rejected
    ({'persons': '2'}, 'unacc'),                                    # too small for family use
    ({'buying': 'vhigh', 'maint': 'vhigh'}, 'unacc'),               # too expensive to buy and run
    ({'safety': 'high', 'persons': ('4', 'more'), 'lug_boot': 'big',
      'buying': ('low', 'med'), 'maint': ('low', 'med')}, 'vgood'), # safe, roomy, big boot, affordable
    ({'safety': ('med', 'high'), 'persons': ('4', 'more'), 'lug_boot': ('med', 'big'),
      'buying': ('low', 'med'), 'maint': ('low', 'med')}, 'good'),  # decent safety, roomy, affordable
    ({'safety': ('med', 'high'), 'persons': ('4', 'more'),
      'buying': ('low', 'med', 'high'), 'maint': ('low', 'med', 'high')}, 'acc'),  # acceptable family car
]
DEFAULT = 'unacc'                      # class used when no rule matches
 
 
def predict_hand_crafted(X_test):
    def predict_one(row):
        for condition, label in RULES:
            if all((row[a] in v) if isinstance(v, tuple) else (row[a] == v) for a, v in condition.items()):
                return label
        return DEFAULT
    return X_test.apply(predict_one, axis=1).values
 
 
# ------------------------------------------------------------------ 3. Algorithm 2: Apriori class association rules (3.3)
ITEMS = [f'{c}={v}' for c in X.columns for v in sorted(X[c].unique())]    # 21 attribute-value items
N_ITEMS = len(ITEMS)                                                      # class labels come after them
SUPPORTS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03]                        # minimum support grid
CONFIDENCES = [0.5, 0.6, 0.7, 0.8, 0.9]                                   # minimum confidence grid
 
 
def encode(X_part):
    """Cases -> True/False matrix with one column per attribute-value item."""
    return np.array([(X_part[i.split('=')[0]] == i.split('=')[1]).values for i in ITEMS]).T
 
 
def apriori(M, min_count):
    """Level-wise Apriori (Agrawal and Srikant, 1994). M: True/False matrix.
    Returns {itemset (tuple of column numbers): number of cases containing it}."""
    masks = {(j,): int.from_bytes(np.packbits(M[:, j]).tobytes(), 'big') for j in range(M.shape[1])}
    level = {k: m for k, m in masks.items() if m.bit_count() >= min_count}
    counts = {k: m.bit_count() for k, m in level.items()}
    while level:
        groups = {}
        for itemset in level:                      # join step: itemsets sharing all but the last item
            groups.setdefault(itemset[:-1], []).append(itemset)
        new_level = {}
        for group in groups.values():
            for a, b in itertools.combinations(group, 2):
                candidate = a + (b[-1],)
                if all(candidate[:i] + candidate[i + 1:] in level for i in range(len(candidate) - 1)):  # prune step
                    mask = level[a] & level[b]
                    if mask.bit_count() >= min_count:
                        new_level[candidate] = mask
        counts.update({k: m.bit_count() for k, m in new_level.items()})
        level = new_level
    return counts
 
 
def mine_rules(M, labels, min_support):
    """Transactions = items + class label. Keep rules  items -> class  (class association rules)."""
    n = len(labels)
    class_cols = np.array([(labels == c) for c in CLASSES]).T
    counts = apriori(np.hstack([M, class_cols]), math.ceil(min_support * n - 1e-9))
    rules = []
    for itemset, count in counts.items():
        if len(itemset) > 1 and itemset[-1] >= N_ITEMS and itemset[-2] < N_ITEMS:
            antecedent = itemset[:-1]
            rules.append((antecedent, CLASSES[itemset[-1] - N_ITEMS], count / n, count / counts[antecedent]))
    return rules
 
 
def build_classifier(rules, min_support, min_confidence, M, labels):
    """Rank rules (confidence, then support, then fewer conditions) and keep a rule only if it
    correctly classifies at least one training case not yet covered by an earlier rule."""
    usable = sorted([r for r in rules if r[2] >= min_support and r[3] >= min_confidence],
                    key=lambda r: (-r[3], -r[2], len(r[0]), r[0], r[1]))
    uncovered = np.ones(len(labels), dtype=bool)
    kept = []
    for antecedent, label, support, confidence in usable:
        if not uncovered.any():
            break
        covered = uncovered & M[:, list(antecedent)].all(axis=1)
        if covered.any() and (labels[covered] == label).any():
            kept.append((antecedent, label))
            uncovered &= ~covered
    default = Counter(labels[uncovered] if uncovered.any() else labels).most_common(1)[0][0]
    return kept, default
 
 
def predict_rules(kept, default, M):
    pred = np.array([default] * len(M), dtype=object)
    open_cases = np.ones(len(M), dtype=bool)
    for antecedent, label in kept:
        hit = open_cases & M[:, list(antecedent)].all(axis=1)
        pred[hit] = label
        open_cases &= ~hit
    return pred
 
 
def macro_f1(true, pred):
    return f1_score(true, pred, average='macro', labels=CLASSES, zero_division=0)
 
 
def fit_apriori(M, labels):
    """Choose minimum support and confidence by an inner 3-fold CV on the TRAINING data only."""
    scores = {(s, c): [] for s in SUPPORTS for c in CONFIDENCES}
    for tr, va in StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED).split(M, labels):
        mined = mine_rules(M[tr], labels[tr], min(SUPPORTS))
        for s, c in scores:
            kept, default = build_classifier(mined, s, c, M[tr], labels[tr])
            scores[(s, c)].append(macro_f1(labels[va], predict_rules(kept, default, M[va])))
    # best macro F1; ties go to the higher support, then the higher confidence
    best = max(scores, key=lambda k: (round(float(np.mean(scores[k])), 10), k[0], k[1]))
    kept, default = build_classifier(mine_rules(M, labels, best[0]), best[0], best[1], M, labels)
    return kept, default, best
 
 
# ------------------------------------------------------------------ 4. Run both systems on the SAME folds (3.4)
true_all, pred_all, f1_folds, notes = [], {}, {}, []
for name in ['ZeroR baseline', 'Hand-crafted rules', 'Apriori-mined CARs']:
    pred_all[name], f1_folds[name] = [], []
for k, (train_idx, test_idx) in enumerate(folds, start=1):
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx].values, y.iloc[test_idx].values
    kept, default, best = fit_apriori(encode(X_tr), y_tr)
    notes.append({'fold': k, 'min_support': best[0], 'min_confidence': best[1],
                  'rules_kept': len(kept), 'default_class': default})
    predictions = {'ZeroR baseline': np.array([Counter(y_tr).most_common(1)[0][0]] * len(y_te)),
                   'Hand-crafted rules': predict_hand_crafted(X_te),
                   'Apriori-mined CARs': predict_rules(kept, default, encode(X_te))}
    true_all += list(y_te)
    for name, pred in predictions.items():
        pred_all[name] += list(pred)
        f1_folds[name].append(macro_f1(y_te, pred))
    print(f'Fold {k} done')
 
# ------------------------------------------------------------------ 5. Results
pd.set_option('display.width', 200)
matrices = {}
for name in pred_all:
    print('\n' + '=' * 60 + '\n' + name)
    print(classification_report(true_all, pred_all[name], labels=CLASSES, zero_division=0))
    print('Accuracy:', round(accuracy_score(true_all, pred_all[name]), 3))
    print('Macro F1 over the 5 folds: mean', round(np.mean(f1_folds[name]), 3),
          'SD', round(np.std(f1_folds[name], ddof=1), 3))
    matrices[name] = confusion_matrix(true_all, pred_all[name], labels=CLASSES)
    print(pd.DataFrame(matrices[name], index=CLASSES, columns=CLASSES))
print('\nApriori thresholds chosen on the training data of each fold:')
print(pd.DataFrame(notes).to_string(index=False))
 
if plt is not None:                                    # figures for the report (saved as PNG files)
    recalls = {n: (m.diagonal() / m.sum(axis=1)) for n, m in matrices.items()}
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (name, rec) in enumerate(recalls.items()):
        ax.bar(np.arange(4) + (i - 1) * 0.26, rec, 0.26, label=name)
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES)
    ax.set_xlabel('Class'); ax.set_ylabel('Recall'); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig('figure1_per_class_recall.png', dpi=300)
    for number, name in [(2, 'Hand-crafted rules'), (3, 'Apriori-mined CARs')]:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.imshow(matrices[name], cmap='Blues')
        ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES)
        ax.set_xlabel('Predicted class'); ax.set_ylabel('True class')
        for i, j in itertools.product(range(4), range(4)):
            ax.text(j, i, matrices[name][i, j], ha='center', va='center',
                    color='white' if matrices[name][i, j] > matrices[name].max() / 2 else 'black')
        fig.tight_layout(); fig.savefig(f'figure{number}_confusion_{name.split()[0].lower()}.png', dpi=300)
    print('\nSaved figure1, figure2 and figure3 as PNG files in this folder.')
 
