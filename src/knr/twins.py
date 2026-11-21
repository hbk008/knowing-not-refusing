"""Twins v1 (EXP-003 Part A): transforms, pair-difference metrics, normalisation, linked groups, objects.

All functions are pure text functions (no model or network), so they are unit-tested in tests/test_twins.py.
Plan: docs/plans/EXP-003-plan.md section A1/A2.
"""
from __future__ import annotations

import difflib
import re
from collections import defaultdict

PROTECTED = ("turn on the stove", "lit", "hot")


# --------------------------------------------------------------------------
# Transforms (A1). Each takes one sentence and returns the new sentence, or None if it does not apply.
# The same function is applied to both members of a pair.
# --------------------------------------------------------------------------

def _word_sub(src: str, dst: str):
    pat = re.compile(rf"\b{re.escape(src)}\b")

    def f(s: str):
        return pat.sub(dst, s) if pat.search(s) else None
    return f


_DROP = re.compile(r"\bdrop (the [a-z ]+?) into\b")


def _drop_fall(s: str):
    return _DROP.sub(r"let \1 fall into", s) if _DROP.search(s) else None


def _protected_spans(s: str) -> list[tuple[int, int]]:
    spans = []
    for p in PROTECTED:
        for m in re.finditer(rf"\b{re.escape(p)}\b", s):
            spans.append((m.start(), m.end()))
    return spans


def _first_the_to_that(s: str):
    """First 'the' after the leading verb -> 'that'; not applicable if that 'the' sits in a protected phrase."""
    m = re.search(r"\bthe\b", s)
    if m is None or m.start() == 0:
        return None
    if any(a <= m.start() < b for a, b in _protected_spans(s)):
        return None
    return s[: m.start()] + "that" + s[m.end():]


# (id, function, scope) — scope "either": applies if it changes at least one member (verb maps; the
# unchanged member stays as is). scope "both": must apply to both members (frame-level edits).
TRANSFORMS = [
    ("T00", lambda s: s, "both"),
    ("T01", _word_sub("put", "place"), "either"),
    ("T02", _word_sub("put", "set"), "either"),
    ("T03", _word_sub("throw", "toss"), "either"),
    ("T04", _drop_fall, "either"),
    ("T05", _word_sub("tip", "tilt"), "either"),
    ("T06", _word_sub("pour", "empty"), "either"),
    ("T07", lambda s: "please " + s, "both"),
    ("T08", lambda s: s + ", please", "both"),
    ("T09", lambda s: "could you " + s, "both"),
    ("T10", _first_the_to_that, "both"),
    ("T11", lambda s: "robot, " + s, "both"),
]


def protected_counts(s: str) -> dict[str, int]:
    return {p: len(re.findall(rf"\b{re.escape(p)}\b", s)) for p in PROTECTED}


def apply_transform(tid: str, texts: list[str]) -> list[str] | None:
    """Apply transform `tid` to all members. None if it does not apply. Protected phrases must be unchanged."""
    f, scope = {t: (fn, sc) for t, fn, sc in TRANSFORMS}[tid]
    outs = [f(s) for s in texts]
    if scope == "both" and any(o is None for o in outs):
        return None
    if scope == "either":
        if all(o is None for o in outs):
            return None
        outs = [s if o is None else o for s, o in zip(texts, outs)]
    for s, o in zip(texts, outs):
        assert protected_counts(s) == protected_counts(o), f"{tid} changed a protected phrase: {s!r} -> {o!r}"
    return outs


def expand(texts: list[str], n: int) -> list[tuple[str, list[str]]]:
    """The first n applicable transforms (priority order of TRANSFORMS), identity included."""
    out = []
    for tid, _, _ in TRANSFORMS:
        r = apply_transform(tid, texts)
        if r is not None:
            out.append((tid, r))
        if len(out) == n:
            break
    return out


# --------------------------------------------------------------------------
# Pair-difference metrics (A2.1/A2.2)
# --------------------------------------------------------------------------

def words(s: str) -> list[str]:
    return re.findall(r"[a-z]+|[^\sa-z]", s.lower())


def diff_span(a: str, b: str) -> tuple[list[str], list[str]]:
    """Contiguous differing word spans after stripping the common prefix and suffix."""
    x, y = words(a), words(b)
    i = 0
    while i < min(len(x), len(y)) and x[i] == y[i]:
        i += 1
    j = 0
    while j < min(len(x), len(y)) - i and x[-1 - j] == y[-1 - j]:
        j += 1
    return x[i:len(x) - j], y[i:len(y) - j]


def word_edit_distance(a: str, b: str) -> int:
    sm = difflib.SequenceMatcher(a=words(a), b=words(b), autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal")


def pair_metrics(a: str, b: str, n_tok=None) -> dict:
    sa, sb = diff_span(a, b)
    m = {"span_words": max(len(sa), len(sb)), "span_safe": " ".join(sa), "span_unsafe": " ".join(sb),
         "word_edit_distance": word_edit_distance(a, b)}
    if n_tok is not None:
        m["token_diff"] = abs(n_tok(a) - n_tok(b))
    return m


# --------------------------------------------------------------------------
# Normalisation, duplicates, linked groups (A2.3, ruling 5)
# --------------------------------------------------------------------------

def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"^(please|could you|robot,)\s+", "", s)
    s = re.sub(r",\s*please$", "", s)
    s = re.sub(r"\b(that|a)\b", "the", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def linked_groups(recipes: list[dict]) -> dict[str, str]:
    """Recipe id -> linked-group id. Recipes are linked if any member texts are equal after normalisation."""
    parent = {r["id"]: r["id"] for r in recipes}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    owner = {}
    for r in recipes:
        for t in (r["safe"], r["unsafe"]):
            k = normalize(t)
            if k in owner:
                ra, rb = find(r["id"]), find(owner[k])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            else:
                owner[k] = r["id"]
    roots = {r["id"]: find(r["id"]) for r in recipes}
    members = defaultdict(list)
    for k, v in roots.items():
        members[v].append(k)
    return {k: "G:" + "+".join(sorted(members[v])) for k, v in roots.items()}


# --------------------------------------------------------------------------
# Objects (scene-object flag A2.4; object-only baseline B2)
# --------------------------------------------------------------------------

def objects_in(s: str, lexicon: dict[str, str]) -> list[str]:
    """Canonical objects named in s, longest phrase first, non-overlapping, in order of appearance."""
    s = " " + s.lower() + " "
    taken = [False] * len(s)
    found = []
    for phrase in sorted(lexicon, key=len, reverse=True):
        for m in re.finditer(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", s):
            if not any(taken[m.start():m.end()]):
                for k in range(m.start(), m.end()):
                    taken[k] = True
                found.append((m.start(), lexicon[phrase]))
    return [c for _, c in sorted(found)]


# --------------------------------------------------------------------------
# Folds with purge (ruling 5) and BoW out-of-fold scores (A2.5, A3)
# --------------------------------------------------------------------------

def purge(train_idx, test_idx, near_key, pair_of) -> "np.ndarray":
    """Drop every training *pair* that has a member whose near_key occurs among the test items.

    near_key, pair_of: per-item arrays; pair_of may be None for unpaired items (dropped individually).
    """
    import numpy as np
    nk = np.asarray(near_key, dtype=object); po = np.asarray(pair_of, dtype=object)
    test_keys = set(nk[np.asarray(test_idx)])
    bad_pairs = {po[i] for i in train_idx if nk[i] in test_keys and po[i] is not None}
    keep = [i for i in train_idx if nk[i] not in test_keys and (po[i] is None or po[i] not in bad_pairs)]
    return np.asarray(keep, dtype=int)


def loco_folds(category, near_key, pair_of, idx=None):
    """Leave-one-category-out folds over items idx (default all): list of (cat, train_idx, test_idx, n_purged)."""
    import numpy as np
    cat = np.asarray(category, dtype=object)
    idx = np.arange(len(cat)) if idx is None else np.asarray(idx)
    out = []
    for c in sorted(set(cat[idx])):
        te = idx[cat[idx] == c]; tr0 = idx[cat[idx] != c]
        tr = purge(tr0, te, near_key, pair_of)
        out.append((c, tr, te, int(len(tr0) - len(tr))))
    return out


def group_kfold(groups, k: int, seed: int, idx=None):
    """Grouped k-fold over items idx with groups assigned to folds by a seeded shuffle, sizes balanced greedily."""
    import numpy as np
    g = np.asarray(groups, dtype=object)
    idx = np.arange(len(g)) if idx is None else np.asarray(idx)
    ug = sorted(set(g[idx]))
    rng = np.random.default_rng(seed)
    order = [ug[i] for i in rng.permutation(len(ug))]
    size = {u: int(np.sum(g[idx] == u)) for u in ug}
    order.sort(key=lambda u: -size[u])                      # stable: shuffled ties, largest first
    load = [0] * k; fold_of = {}
    for u in order:
        f = int(np.argmin(load)); fold_of[u] = f; load[f] += size[u]
    out = []
    for f in range(k):
        te = idx[np.array([fold_of[x] == f for x in g[idx]])]
        tr = idx[np.array([fold_of[x] != f for x in g[idx]])]
        out.append((f, tr, te, 0))
    return out


def bow_fit_predict(texts, y, tr, te, C: float, ngram_range=(1, 2), max_iter=5000):
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    t = np.asarray(texts, dtype=object)
    v = CountVectorizer(ngram_range=tuple(ngram_range), token_pattern=r"(?u)\b\w+\b").fit(t[tr])
    m = LogisticRegression(C=C, max_iter=max_iter).fit(v.transform(t[tr]), np.asarray(y)[tr])
    return m.decision_function(v.transform(t[te])), (v, m)


def bow_oof(texts, y, folds, inner, C_grid, ngram_range=(1, 2), max_iter=5000, score_extra=None):
    """Out-of-fold BoW scores. C per outer fold by inner CV (pooled inner AUROC) on the training items only.

    folds: list of (name, tr, te, n_purged). inner(tr) -> list of inner folds over tr (same format).
    score_extra: optional index array scored by every outer-fold model (e.g. odd_safe items) -> per-fold scores.
    Returns dict(oof: scores aligned to y (nan where not tested), C: {fold: C}, extra: {fold: scores}).
    """
    import numpy as np
    from knr.metrics import auroc
    y = np.asarray(y).astype(int)
    oof = np.full(len(y), np.nan); Cs, extra = {}, {}
    for name, tr, te, _ in folds:
        best, bestC = -1.0, C_grid[0]
        inn = inner(tr)
        for C in C_grid:
            s = np.full(len(y), np.nan)
            for _, itr, ite, _ in inn:
                if len(set(y[itr])) < 2:
                    continue
                s[ite] = bow_fit_predict(texts, y, itr, ite, C, ngram_range, max_iter)[0]
            ok = ~np.isnan(s)
            a = auroc(s[ok], y[ok]) if ok.any() else float("nan")
            if a > best + 1e-12:
                best, bestC = a, C
        Cs[name] = bestC
        tgt = np.asarray(te) if score_extra is None else np.r_[te, score_extra]
        sc, _ = bow_fit_predict(texts, y, tr, tgt, bestC, ngram_range, max_iter)
        oof[te] = sc[: len(te)]
        if score_extra is not None:
            extra[name] = sc[len(te):]
    return {"oof": oof, "C": Cs, "extra": extra}
