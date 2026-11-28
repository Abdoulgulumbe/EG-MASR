#!/usr/bin/env python3
"""
EG-MASR: Explainable and Grounded Multi-Agent Scientific Research Assistant
Full experiment pipeline (re-implementation from the manuscript description).

Usage:
    python egmasr.py run                 # run the complete experiment (default)
    python egmasr.py run --no-nli        # lexical verifier only (no transformer model)
    python egmasr.py run --quick         # fast smoke test on a small subset
    python egmasr.py validate-repro      # score the manually annotated reproducibility sheet

All results are written to ./outputs/
"""
import argparse
import json
import math
import os
import platform
import random
import re
import shutil
import string
import sys
import tarfile
import time
import urllib.request
from collections import Counter, OrderedDict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
DEFAULT_NLI = "cross-encoder/nli-deberta-v3-base"
FALLBACK_NLI = "cross-encoder/nli-distilroberta-base"
TOP_K = 5
NLI_DOCS = 3          # retrieved abstracts passed to the NLI verifier
NLI_SENTS = 3         # best-matching sentences per abstract
PAPER_WEIGHTS = (0.4, 0.3, 0.2, 0.1)
PAPER_TAU = 0.45


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 1. Data acquisition (Dataset agent)
# ---------------------------------------------------------------------------
NEEDED = ["corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl"]


def _find_data_files():
    for base in [DATA_DIR, DATA_DIR / "data"]:
        if all((base / f).exists() for f in NEEDED):
            return base
    return None


def _safe_extract(tar, dest):
    dest = dest.resolve()
    for m in tar.getmembers():
        target = (dest / m.name).resolve()
        if not str(target).startswith(str(dest)) or m.issym() or m.islnk():
            raise RuntimeError(f"Unsafe path in archive: {m.name}")
    try:
        tar.extractall(dest, filter="data")
    except TypeError:
        tar.extractall(dest)


def get_scifact():
    DATA_DIR.mkdir(exist_ok=True)
    base = _find_data_files()
    if base:
        return base
    tgz = DATA_DIR / "data.tar.gz"
    if not tgz.exists():
        log(f"Downloading SciFact from {SCIFACT_URL} ...")
        try:
            urllib.request.urlretrieve(SCIFACT_URL, tgz)
        except Exception as e:
            if tgz.exists():
                tgz.unlink()
            sys.exit(
                "\nCould not download SciFact automatically (" + str(e) + ").\n"
                "Please download this file in your web browser:\n  " + SCIFACT_URL + "\n"
                "and put it in the folder:\n  " + str(DATA_DIR) + "\nthen run the script again.\n")
    log("Extracting SciFact ...")
    with tarfile.open(tgz, "r:gz") as tar:
        _safe_extract(tar, DATA_DIR)
    base = _find_data_files()
    if not base:
        sys.exit("SciFact files not found after extraction. Expected: " + ", ".join(NEEDED))
    return base


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def claim_label(c):
    ev = c.get("evidence") or {}
    if not ev:
        return "NOT_ENOUGH_INFO"
    labels = Counter()
    for doc_ev in ev.values():
        for e in doc_ev:
            labels[e["label"]] += 1
    return "SUPPORT" if labels.get("SUPPORT", 0) >= labels.get("CONTRADICT", 0) else "CONTRADICT"


def load_data(base, quick=False):
    corpus = read_jsonl(base / "corpus.jsonl")
    train = read_jsonl(base / "claims_train.jsonl")
    dev = read_jsonl(base / "claims_dev.jsonl")
    for split in (train, dev):
        for c in split:
            c["orig_label"] = claim_label(c)
            c["y"] = 1 if c["orig_label"] == "SUPPORT" else 0
            c["gold_docs"] = [int(d) for d in (c.get("cited_doc_ids") or [])]
    if quick:
        rng = random.Random(SEED)
        train = rng.sample(train, min(120, len(train)))
        dev = rng.sample(dev, min(60, len(dev)))
    return corpus, train, dev


# ---------------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------------
_PUNCT = re.compile("[" + re.escape(string.punctuation) + "]")
_WS = re.compile(r"\s+")


def preprocess(text):
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def content_tokens(text, stop):
    return {t for t in preprocess(text).split() if t not in stop and len(t) > 2}


# ---------------------------------------------------------------------------
# 3. Retrieval agent (TF-IDF + cosine)
# ---------------------------------------------------------------------------
class Retriever:
    def __init__(self, corpus):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.docs = corpus
        self.doc_ids = [int(d["doc_id"]) for d in corpus]
        self.id2idx = {d: i for i, d in enumerate(self.doc_ids)}
        self.raw = [(d.get("title") or "") + ". " + " ".join(d.get("abstract") or []) for d in corpus]
        self.vec = TfidfVectorizer(preprocessor=preprocess, stop_words="english", sublinear_tf=True)
        self.D = self.vec.fit_transform(self.raw)

    def search(self, query, k=10):
        q = self.vec.transform([query])
        sims = (self.D @ q.T).toarray().ravel()
        top = np.argsort(-sims)[:k]
        return [(self.doc_ids[i], float(sims[i])) for i in top]

    def sentences(self, doc_id):
        d = self.docs[self.id2idx[doc_id]]
        return list(d.get("abstract") or [])

    def best_sentences(self, query, doc_id, n):
        sents = self.sentences(doc_id)
        if not sents:
            return []
        S = self.vec.transform(sents)
        q = self.vec.transform([query])
        sims = (S @ q.T).toarray().ravel()
        order = np.argsort(-sims)[:n]
        return [(int(i), sents[i], float(sims[i])) for i in order]


def retrieval_metrics(ranked, gold, k=TOP_K):
    gold = set(gold)
    if not gold:
        return None
    ids = [d for d, _ in ranked]
    hits_k = [1 if d in gold else 0 for d in ids[:k]]
    rec = lambda n: len(gold & set(ids[:n])) / len(gold)
    rr = 0.0
    for i, d in enumerate(ids[:10]):
        if d in gold:
            rr = 1.0 / (i + 1)
            break
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits_k))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return {"recall@1": rec(1), "recall@5": rec(5), "recall@10": rec(10), "mrr@10": rr, "ndcg@5": dcg / idcg,
            "gold_rank": next((i + 1 for i, d in enumerate(ids) if d in gold), None)}


# ---------------------------------------------------------------------------
# 4. Lexical verification features (Citation verification agent, original design)
# ---------------------------------------------------------------------------
SUPPORT_CUES = ["increase", "increases", "increased", "associated", "association", "significant", "significantly",
                "demonstrate", "demonstrated", "demonstrates", "show", "shows", "showed", "shown", "confirm",
                "confirmed", "consistent", "improve", "improved", "improves", "promote", "promotes", "induce",
                "induces", "induced", "enhance", "enhanced", "correlated", "correlation", "required", "essential",
                "effective", "reduces", "reduced", "higher", "lower", "leads", "results in", "caused", "causes"]
REFUTE_CUES = ["not", "no", "did not", "does not", "do not", "no significant", "not significant", "failed", "fail",
               "fails", "unable", "neither", "nor", "without", "contrary", "unlike", "however", "although",
               "inconsistent", "absence", "lack", "lacked", "unaffected", "unchanged", "independent of",
               "rather than", "despite", "nonsignificant", "non-significant"]


def cue_score(text, cues):
    t = " " + preprocess(text) + " "
    n = sum(t.count(" " + preprocess(c) + " ") for c in cues)
    return min(n / 3.0, 1.0)


def lexical_features(claim, ranked, retriever, stop):
    top_id, top_sim = ranked[0]
    doc_text = retriever.raw[retriever.id2idx[top_id]]
    ct = content_tokens(claim, stop)
    dt = content_tokens(doc_text, stop)
    overlap = len(ct & dt) / max(len(ct), 1)
    return {"R": top_sim, "O": overlap, "S": cue_score(doc_text, SUPPORT_CUES), "F": cue_score(doc_text, REFUTE_CUES)}


# ---------------------------------------------------------------------------
# 5. NLI verifier (improved verification agent)
# ---------------------------------------------------------------------------
class NLIScorer:
    def __init__(self, model_name):
        if os.environ.get("EGMASR_FAKE_NLI") == "1":       # used only for software testing
            self.fake = True
            self.name = "FAKE-NLI-FOR-TESTING"
            log("WARNING: using FAKE NLI scores (testing mode). Results are NOT valid.")
            return
        self.fake = False
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_grad_enabled(False)
        self.torch = torch
        last_err = None
        for name in [model_name, FALLBACK_NLI] if model_name != FALLBACK_NLI else [model_name]:
            try:
                log(f"Loading NLI model {name} (first time downloads it) ...")
                self.tok = AutoTokenizer.from_pretrained(name)
                self.model = AutoModelForSequenceClassification.from_pretrained(name).eval()
                self.name = name
                break
            except Exception as e:
                last_err = e
                log(f"  could not load {name}: {e}")
        else:
            raise RuntimeError(f"No NLI model could be loaded: {last_err}")
        lab = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.ent = next(i for i, l in lab.items() if "entail" in l)
        self.con = next(i for i, l in lab.items() if "contra" in l)

    def score(self, premises, hypothesis, batch=16):
        """Return list of (p_entail, p_contradict) for each premise."""
        if self.fake:
            out = []
            h = set(preprocess(hypothesis).split())
            for p in premises:
                ov = len(h & set(preprocess(p).split())) / max(len(h), 1)
                neg = 0.3 if re.search(r"\b(not|no|without|fail)", p.lower()) else 0.0
                out.append((min(ov, 1.0) * (1 - neg), min(neg + 0.1, 1.0)))
            return out
        res = []
        for i in range(0, len(premises), batch):
            ps = premises[i:i + batch]
            enc = self.tok(ps, [hypothesis] * len(ps), truncation=True, max_length=256, padding=True,
                           return_tensors="pt")
            probs = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().numpy()
            res += [(float(r[self.ent]), float(r[self.con])) for r in probs]
        return res


def nli_evidence(claim, ranked, retriever, scorer):
    cands = []
    for doc_id, _ in ranked[:NLI_DOCS]:
        for si, sent, sim in retriever.best_sentences(claim, doc_id, NLI_SENTS):
            cands.append({"doc_id": doc_id, "sent_idx": si, "sentence": sent, "tfidf": sim})
    if not cands:
        return {"E": 0.0, "C": 0.0, "evidence": []}
    scores = scorer.score([c["sentence"] for c in cands], claim)
    for c, (e, k) in zip(cands, scores):
        c["p_entail"], c["p_contradict"] = round(e, 4), round(k, 4)
    E = max(c["p_entail"] for c in cands)
    C = max(c["p_contradict"] for c in cands)
    cands.sort(key=lambda c: -max(c["p_entail"], c["p_contradict"]))
    return {"E": E, "C": C, "evidence": cands[:3]}


# ---------------------------------------------------------------------------
# 6. Reproducibility assessment agent
# ---------------------------------------------------------------------------
REPRO_PATTERNS = OrderedDict([
    ("Dataset Availability", r"\b(data ?sets?|publicly available|data (?:are|is) (?:publicly |freely )?available|database|repository|accession (?:number|code)|data availability|cohort data)\b"),
    ("Code Availability", r"(github\.com|gitlab|bitbucket|zenodo|source code|code (?:is|are) (?:publicly |freely )?available|open[- ]source (?:software|code|implementation)|software (?:is )?(?:freely )?available)"),
    ("Hyperparameter Disclosure", r"\b(hyper-?parameters?|learning rate|batch size|number of epochs|epochs|regulari[sz]ation (?:parameter|strength)|dropout rate|parameter settings?)\b"),
    ("Baseline Comparison", r"\b(compared (?:with|to)|in comparison|comparison (?:with|to|of)|baseline|control group|controls|versus|vs\.?|placebo|outperform\w*)\b"),
    ("Metric Clarity", r"\b(accuracy|precision|recall|f1|sensitivity|specificity|auc|roc|odds ratio|hazard ratio|relative risk|risk ratio|mean squared error|rmse|mae|area under)\b"),
    ("Statistical Reporting", r"(\bp\s*[<=>≤≥]\s*0?\.\d+|\bp[- ]?values?\b|confidence intervals?|\b95\s*%\s*ci\b|\bci\b|statistically significant|standard deviation|\bsd\b|±|\bt-test\b|chi-square|anova)"),
])
REPRO_RE = {k: re.compile(v, re.IGNORECASE) for k, v in REPRO_PATTERNS.items()}


def repro_indicators(text):
    ind = {k: int(bool(rx.search(text))) for k, rx in REPRO_RE.items()}
    rs = sum(ind.values()) / len(ind)
    level = "Low" if rs <= 1 / 3 else ("Moderate" if rs <= 2 / 3 else "High")
    return ind, rs, level


# ---------------------------------------------------------------------------
# 7. Metrics, tuning, statistics
# ---------------------------------------------------------------------------
def metrics(y, p):
    from sklearn.metrics import confusion_matrix, matthews_corrcoef, precision_recall_fscore_support
    y, p = np.asarray(y), np.asarray(p)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    P, R, F, _ = precision_recall_fscore_support(y, p, labels=[0, 1], zero_division=0)
    return OrderedDict([
        ("accuracy", float((tp + tn) / len(y))),
        ("precision_pos", float(P[1])), ("recall_pos", float(R[1])), ("f1_pos", float(F[1])),
        ("precision_neg", float(P[0])), ("recall_neg", float(R[0])), ("f1_neg", float(F[0])),
        ("macro_precision", float(P.mean())), ("macro_recall", float(R.mean())), ("macro_f1", float(F.mean())),
        ("mcc", float(matthews_corrcoef(y, p)) if len(set(p)) > 1 and len(set(y)) > 1 else 0.0),
        ("tp", int(tp)), ("fp", int(fp)), ("fn", int(fn)), ("tn", int(tn)),
        ("predicted_supported", int(tp + fp)), ("n", int(len(y)))])


def macro_f1(y, p):
    from sklearn.metrics import f1_score
    return f1_score(y, p, average="macro", zero_division=0)


def fast_macro_f1(y, p):
    y = np.asarray(y).astype(bool); p = np.asarray(p).astype(bool)
    f = []
    for yy, pp in ((y, p), (~y, ~p)):
        tp = np.sum(yy & pp); fp = np.sum(~yy & pp); fn = np.sum(yy & ~pp)
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def tune_threshold(scores, y):
    """Pick the threshold that maximises macro F1 on the validation split."""
    scores = np.asarray(scores, dtype=float)
    cands = np.unique(np.round(np.concatenate([scores, np.linspace(scores.min(), scores.max(), 101)]), 6))
    med = np.median(scores)
    best = max(cands, key=lambda t: (round(fast_macro_f1(y, scores >= t), 10), -abs(t - med)))
    return float(best)


def bootstrap_ci(y, p, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        vals.append(macro_f1(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar_p(y, a, b):
    from scipy.stats import binomtest
    y, a, b = map(np.asarray, (y, a, b))
    ca, cb = a == y, b == y
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(n01, n01 + n10, 0.5).pvalue)


# ---------------------------------------------------------------------------
# 8. Main experiment
# ---------------------------------------------------------------------------
def run(args):
    t_start = time.time()
    set_seed()
    for d in (OUT_DIR, FIG_DIR, TAB_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    from sklearn.model_selection import train_test_split
    stop = set(ENGLISH_STOP_WORDS)

    base = get_scifact()
    corpus, train, test = load_data(base, quick=args.quick)
    fit, val = train_test_split(train, test_size=0.2, random_state=SEED, stratify=[c["y"] for c in train])
    log(f"Corpus: {len(corpus)} abstracts | train/fit: {len(fit)} | validation: {len(val)} | test (SciFact dev): {len(test)}")

    # ---- dataset table
    rows = []
    for name, part in [("Training (fit)", fit), ("Validation", val), ("Test (evaluation)", test)]:
        cnt = Counter(c["orig_label"] for c in part)
        rows.append(OrderedDict([("Split", name), ("Claims", len(part)), ("SUPPORT", cnt["SUPPORT"]),
                                 ("CONTRADICT", cnt["CONTRADICT"]), ("NOT_ENOUGH_INFO", cnt["NOT_ENOUGH_INFO"]),
                                 ("Supported (binary)", sum(c["y"] for c in part)),
                                 ("Unsupported (binary)", sum(1 - c["y"] for c in part))]))
    ds_table = pd.DataFrame(rows)
    ds_table.to_csv(TAB_DIR / "table_dataset.csv", index=False)

    # ---- retrieval
    log("Building TF-IDF index ...")
    t0 = time.time()
    retriever = Retriever(corpus)
    index_time = time.time() - t0
    all_claims = fit + val + test
    ranked, ret_time = {}, {}
    for c in all_claims:
        t0 = time.time()
        ranked[c["id"]] = retriever.search(c["claim"], k=10)
        ret_time[c["id"]] = time.time() - t0
    ret_rows = []
    for c in test:
        m = retrieval_metrics(ranked[c["id"]], c["gold_docs"])
        if m:
            ret_rows.append({"claim_id": c["id"], **m})
    ret_df = pd.DataFrame(ret_rows)
    ret_df.to_csv(TAB_DIR / "retrieval_per_claim.csv", index=False)
    ret_summary = OrderedDict((k, float(ret_df[k].mean())) for k in ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@5"])
    ret_summary["claims_with_gold_in_top5"] = int((ret_df["recall@5"] > 0).sum())
    ret_summary["claims_gold_ranked_first"] = int((ret_df["gold_rank"] == 1).sum())
    ret_summary["claims_evaluated"] = int(len(ret_df))
    log("Retrieval: " + ", ".join(f"{k}={v:.4f}" for k, v in ret_summary.items() if isinstance(v, float)))

    # ---- lexical features
    feats = {}
    for c in all_claims:
        feats[c["id"]] = lexical_features(c["claim"], ranked[c["id"]], retriever, stop)

    # ---- NLI features (cached)
    use_nli = not args.no_nli
    nli = {}
    nli_time = {}
    nli_name = None
    if use_nli:
        try:
            scorer = NLIScorer(args.nli_model)
            nli_name = scorer.name
            cache_f = CACHE_DIR / ("nli_" + re.sub(r"[^A-Za-z0-9]+", "_", nli_name) + (f"_quick" if args.quick else "") + ".json")
            cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
            todo = [c for c in all_claims if str(c["id"]) not in cache]
            log(f"NLI verification on {len(todo)} claims ({len(all_claims) - len(todo)} cached). This is the slow step ...")
            t_last = time.time()
            for i, c in enumerate(todo):
                t0 = time.time()
                r = nli_evidence(c["claim"], ranked[c["id"]], retriever, scorer)
                r["seconds"] = time.time() - t0
                cache[str(c["id"])] = r
                if time.time() - t_last > 30 or i == len(todo) - 1:
                    log(f"  {i + 1}/{len(todo)} claims done")
                    cache_f.write_text(json.dumps(cache), encoding="utf-8")
                    t_last = time.time()
            for c in all_claims:
                nli[c["id"]] = cache[str(c["id"])]
                nli_time[c["id"]] = cache[str(c["id"])]["seconds"]
        except Exception as e:
            log(f"NLI verifier unavailable ({e}). Continuing with the lexical verifier only.")
            use_nli = False

    def X(part, cols):
        return np.array([[{**feats[c["id"]], **({"E": nli[c["id"]]["E"], "C": nli[c["id"]]["C"]} if use_nli else {})}[k]
                          for k in cols] for c in part])

    y_fit = np.array([c["y"] for c in fit])
    y_val = np.array([c["y"] for c in val])
    y_test = np.array([c["y"] for c in test])

    # ---- weighted lexical score (original design)
    def lex_score(part, w):
        F = X(part, ["R", "O", "S", "F"])
        return F[:, 0] * w[0] + F[:, 1] * w[1] + F[:, 2] * w[2] - F[:, 3] * w[3]

    def grid_weights(mask):
        best = None
        steps = np.round(np.arange(0, 1.01, 0.1), 2)
        for w in product(steps, repeat=4):
            if abs(sum(w) - 1) > 1e-6 or any(w[i] > 0 and not mask[i] for i in range(4)):
                continue
            s = lex_score(val, w)
            t = tune_threshold(s, y_val)
            f = fast_macro_f1(y_val, s >= t)
            if best is None or f > best[0]:
                best = (f, w, t)
        return best[1], best[2]

    systems = OrderedDict()   # name -> dict(pred_test, scores_test, info)

    # Random baseline
    rng = np.random.default_rng(SEED)
    systems["Random Baseline"] = {"pred": rng.integers(0, 2, len(test)), "info": "uniform random, seed 42"}
    # Majority
    systems["Majority Class (always Supported)"] = {"pred": np.ones(len(test), int), "info": "predicts Supported"}
    # Retrieval-only
    tR = tune_threshold(X(val, ["R"])[:, 0], y_val)
    systems["Retrieval-Only Baseline"] = {"pred": (X(test, ["R"])[:, 0] >= tR).astype(int), "info": f"R >= {tR:.4f}"}
    # Keyword cue
    kv = X(val, ["S"])[:, 0] - X(val, ["F"])[:, 0]
    tK = tune_threshold(kv, y_val)
    systems["Keyword-Cue Baseline"] = {"pred": ((X(test, ["S"])[:, 0] - X(test, ["F"])[:, 0]) >= tK).astype(int),
                                       "info": f"S - F >= {tK:.4f}"}
    # Classic ML on TF-IDF text (claim + top retrieved abstract)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import LinearSVC

    def pair_text(c):
        return c["claim"] + " [SEP] " + retriever.raw[retriever.id2idx[ranked[c["id"]][0][0]]]
    tv = TfidfVectorizer(preprocessor=preprocess, stop_words="english", sublinear_tf=True, min_df=1)
    Xf = tv.fit_transform([pair_text(c) for c in fit])
    Xt = tv.transform([pair_text(c) for c in test])
    for name, clf in [("Naive Bayes", MultinomialNB()),
                      ("Logistic Regression", LogisticRegression(max_iter=2000, random_state=SEED)),
                      ("Linear SVM", LinearSVC(random_state=SEED))]:
        clf.fit(Xf, y_fit)
        systems[name] = {"pred": clf.predict(Xt).astype(int), "info": "TF-IDF(claim + top abstract), trained on fit split"}

    # Ablation + EG-MASR variants
    ablation = OrderedDict()
    s_paper = lex_score(test, PAPER_WEIGHTS)
    ablation["Lexical EG-MASR, original weights (0.4/0.3/0.2/0.1, tau=0.45)"] = {
        "pred": (s_paper >= PAPER_TAU).astype(int), "info": "as described in the original manuscript"}
    wRO, tRO = grid_weights([1, 1, 0, 0])
    ablation["Retrieval + Overlap"] = {"pred": (lex_score(test, wRO) >= tRO).astype(int), "info": f"w={wRO}, tau={tRO:.4f}"}
    wL, tL = grid_weights([1, 1, 1, 1])
    ablation["Retrieval + Overlap + Cues (lexical EG-MASR, tuned)"] = {
        "pred": (lex_score(test, wL) >= tL).astype(int), "info": f"w={wL}, tau={tL:.4f}"}
    lex_cfg = {"weights": list(map(float, wL)), "tau": tL}
    final_name = "Retrieval + Overlap + Cues (lexical EG-MASR, tuned)"
    final_scores = lex_score(test, wL)
    final_thr = tL
    lr_model = None
    if use_nli:
        dv = X(val, ["E"])[:, 0] - X(val, ["C"])[:, 0]
        tN = tune_threshold(dv, y_val)
        ablation["NLI only (entail - contradict)"] = {
            "pred": ((X(test, ["E"])[:, 0] - X(test, ["C"])[:, 0]) >= tN).astype(int), "info": f"E - C >= {tN:.4f}"}
        cols = ["E", "C", "R", "O", "S", "F"]
        lr_model = LogisticRegression(max_iter=2000, random_state=SEED, class_weight="balanced")
        lr_model.fit(X(fit, cols), y_fit)
        pv = lr_model.predict_proba(X(val, cols))[:, 1]
        tF = tune_threshold(pv, y_val)
        final_scores = lr_model.predict_proba(X(test, cols))[:, 1]
        final_thr = tF
        final_name = "Full EG-MASR (NLI + lexical)"
        ablation[final_name] = {"pred": (final_scores >= tF).astype(int),
                                "info": f"logistic regression on {cols}, threshold {tF:.4f}"}
    systems["Proposed EG-MASR"] = {"pred": ablation[final_name]["pred"], "info": final_name}

    # ---- evaluate
    def table(dct):
        out = []
        for name, s in dct.items():
            m = metrics(y_test, s["pred"])
            lo, hi = bootstrap_ci(y_test, s["pred"])
            m["macro_f1_ci95"] = f"[{lo:.4f}, {hi:.4f}]"
            if name != "Proposed EG-MASR":
                m["mcnemar_p_vs_EGMASR"] = mcnemar_p(y_test, systems["Proposed EG-MASR"]["pred"], s["pred"])
            out.append(OrderedDict([("Method", name), *m.items(), ("Settings", s["info"])]))
        return pd.DataFrame(out)

    base_df = table(systems)
    abl_df = table(ablation)
    base_df.to_csv(TAB_DIR / "table_baselines.csv", index=False)
    abl_df.to_csv(TAB_DIR / "table_ablation.csv", index=False)
    main = metrics(y_test, systems["Proposed EG-MASR"]["pred"])
    main["macro_f1_ci95"] = bootstrap_ci(y_test, systems["Proposed EG-MASR"]["pred"])
    log(f"EG-MASR ({final_name}): accuracy={main['accuracy']:.4f} macroF1={main['macro_f1']:.4f} MCC={main['mcc']:.4f}")

    # ---- reproducibility agent over retrieved documents (test claims)
    docs_seen = OrderedDict()
    for c in test:
        for d, _ in ranked[c["id"]][:TOP_K]:
            docs_seen[d] = True
    rep_rows = []
    for d in docs_seen:
        ind, rs, lvl = repro_indicators(retriever.raw[retriever.id2idx[d]])
        rep_rows.append({"doc_id": d, **ind, "score": rs, "level": lvl})
    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(TAB_DIR / "reproducibility_per_document.csv", index=False)
    rep_summary = OrderedDict([("documents_assessed", int(len(rep_df))),
                               ("average_score", float(rep_df["score"].mean())),
                               ("min_score", float(rep_df["score"].min())), ("max_score", float(rep_df["score"].max()))])
    level_counts = OrderedDict((l, int((rep_df["level"] == l).sum())) for l in ["Low", "Moderate", "High"])
    det_rates = OrderedDict((k, float(rep_df[k].mean())) for k in REPRO_PATTERNS)
    # annotation sheet for manual validation of the detector
    sheet = OUT_DIR / "repro_annotation_sheet.csv"
    if not sheet.exists():
        sample = random.Random(SEED).sample(list(docs_seen), min(30, len(docs_seen)))
        sr = []
        for d in sample:
            ind, _, _ = repro_indicators(retriever.raw[retriever.id2idx[d]])
            row = {"doc_id": d, "text": retriever.raw[retriever.id2idx[d]]}
            for k in REPRO_PATTERNS:
                row["auto_" + k] = ind[k]
                row["manual_" + k] = ""
            sr.append(row)
        pd.DataFrame(sr).to_csv(sheet, index=False, encoding="utf-8-sig")

    # ---- efficiency (per-claim end-to-end time on test claims)
    lat = []
    for c in test:
        t = ret_time[c["id"]] + (nli_time.get(c["id"], 0.0) if use_nli else 0.0)
        lat.append(t)
    lat = np.array(lat)
    mem_mb = None
    try:
        import psutil
        mem_mb = psutil.Process().memory_info().rss / 2 ** 20
    except Exception:
        pass
    eff = OrderedDict([("index_build_seconds", index_time), ("avg_latency_s", float(lat.mean())),
                       ("min_latency_s", float(lat.min())), ("max_latency_s", float(lat.max())),
                       ("throughput_qps", float(1 / lat.mean()) if lat.mean() > 0 else None),
                       ("memory_rss_mb", mem_mb)])

    # ---- explanations / evidence traces
    with open(OUT_DIR / "explanations.jsonl", "w", encoding="utf-8") as f:
        for i, c in enumerate(test):
            top = ranked[c["id"]][0][0]
            ind, rs, lvl = repro_indicators(retriever.raw[retriever.id2idx[top]])
            rec = OrderedDict([
                ("claim_id", c["id"]), ("claim", c["claim"]), ("gold_label", c["orig_label"]),
                ("prediction", "Supported" if systems["Proposed EG-MASR"]["pred"][i] == 1 else "Unsupported"),
                ("confidence", round(float(final_scores[i]), 4)), ("threshold", round(float(final_thr), 4)),
                ("retrieved", [{"doc_id": d, "title": retriever.docs[retriever.id2idx[d]].get("title"),
                                "similarity": round(s, 4), "is_gold": d in c["gold_docs"]} for d, s in ranked[c["id"]][:TOP_K]]),
                ("lexical_scores", {k: round(v, 4) for k, v in feats[c["id"]].items()}),
                ("nli_evidence", nli[c["id"]]["evidence"] if use_nli else None),
                ("top_document_reproducibility", {"indicators": ind, "score": round(rs, 4), "level": lvl})])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- figures
    make_figures(ret_summary, main, base_df, abl_df, rep_df, level_counts, det_rates, lat)

    # ---- environment + summary
    env = OrderedDict([("python", sys.version.split()[0]), ("platform", platform.platform()),
                       ("processor", platform.processor() or platform.machine()), ("seed", SEED)])
    for pkg in ["numpy", "pandas", "sklearn", "scipy", "matplotlib", "torch", "transformers"]:
        try:
            env[pkg] = __import__(pkg).__version__
        except Exception:
            env[pkg] = None
    env["nli_model"] = nli_name if use_nli else None
    env["fake_nli"] = os.environ.get("EGMASR_FAKE_NLI") == "1"
    env["quick_mode"] = bool(args.quick)
    env["total_runtime_minutes"] = round((time.time() - t_start) / 60, 2)

    summary = OrderedDict([
        ("environment", env),
        ("dataset", ds_table.to_dict(orient="records")),
        ("corpus_size", len(corpus)),
        ("retrieval", ret_summary),
        ("verification_final_system", final_name),
        ("verification_main", main),
        ("lexical_tuned_config", lex_cfg),
        ("baselines", base_df.to_dict(orient="records")),
        ("ablation", abl_df.to_dict(orient="records")),
        ("reproducibility", {"summary": rep_summary, "levels": level_counts, "detection_rates": det_rates}),
        ("efficiency", eff)])
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_markdown(summary)
    log(f"Done in {env['total_runtime_minutes']} minutes. Results are in: {OUT_DIR}")


# ---------------------------------------------------------------------------
# 9. Figures and report
# ---------------------------------------------------------------------------
def make_figures(ret, main, base_df, abl_df, rep_df, levels, det, lat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def bar(names, vals, title, ylabel, fname, ylim=1.0, rot=30, labels=True):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        b = ax.bar(names, vals, color="#1f77b4")
        if labels:
            for r in b:
                ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, ylim); ax.set_ylabel(ylabel); ax.set_title(title)
        plt.setp(ax.get_xticklabels(), rotation=rot, ha="right")
        plt.tight_layout(); fig.savefig(FIG_DIR / fname, dpi=200); plt.close(fig)

    bar(["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@5"],
        [ret["recall@1"], ret["recall@5"], ret["recall@10"], ret["mrr@10"], ret["ndcg@5"]],
        "Retrieval Evaluation Metrics", "Score", "fig03_retrieval.png", rot=0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = ["Precision", "Recall", "F1-score"]
    pos = [main["precision_pos"], main["recall_pos"], main["f1_pos"]]
    mac = [main["macro_precision"], main["macro_recall"], main["macro_f1"]]
    x = np.arange(3); w = 0.38
    b1 = ax.bar(x - w / 2, pos, w, label="Supported class", color="#1f77b4")
    b2 = ax.bar(x + w / 2, mac, w, label="Macro average", color="#ff7f0e")
    for bs in (b1, b2):
        for r in bs:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.3f}", ha="center", fontsize=8)
    ax.axhline(main["accuracy"], color="grey", ls="--", lw=1, label=f"Accuracy = {main['accuracy']:.3f}")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("Citation Verification Metrics"); ax.legend(fontsize=8)
    plt.tight_layout(); fig.savefig(FIG_DIR / "fig04_verification.png", dpi=200); plt.close(fig)

    cm = np.array([[main["tn"], main["fp"]], [main["fn"], main["tp"]]])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Unsupported", "Supported"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Unsupported", "Supported"])
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_title("Citation Verification Confusion Matrix")
    plt.tight_layout(); fig.savefig(FIG_DIR / "fig05_confusion_matrix.png", dpi=200); plt.close(fig)

    short = lambda s: (s.replace(" Baseline", "").replace("Majority Class (always Supported)", "Majority class")
                        .replace("Proposed EG-MASR", "EG-MASR"))
    bar([short(n) for n in base_df["Method"]], base_df["accuracy"], "Baseline Comparison Based on Accuracy",
        "Accuracy", "fig06_baselines_accuracy.png")
    bar([short(n) for n in base_df["Method"]], base_df["macro_f1"], "Baseline Comparison Based on Macro F1-score",
        "Macro F1-score", "fig07_baselines_macro_f1.png")

    abl_short = lambda s: (s.replace("Lexical EG-MASR, original weights (0.4/0.3/0.2/0.1, tau=0.45)", "Original lexical\n(paper weights)")
                           .replace("Retrieval + Overlap + Cues (lexical EG-MASR, tuned)", "R + Overlap + Cues")
                           .replace("Retrieval + Overlap", "R + Overlap")
                           .replace("NLI only (entail - contradict)", "NLI only")
                           .replace("Full EG-MASR (NLI + lexical)", "Full EG-MASR"))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    met = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    lab = ["Accuracy", "Macro precision", "Macro recall", "Macro F1"]
    x = np.arange(len(abl_df)); w = 0.2
    for i, (m, l) in enumerate(zip(met, lab)):
        ax.bar(x + (i - 1.5) * w, abl_df[m], w, label=l)
    ax.set_xticks(x); ax.set_xticklabels([abl_short(n) for n in abl_df["Method"]], fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("Score"); ax.set_title("Ablation Study"); ax.legend(fontsize=8, ncol=4, loc="upper left")
    plt.tight_layout(); fig.savefig(FIG_DIR / "fig08_ablation.png", dpi=200); plt.close(fig)

    bar(list(levels.keys()), list(levels.values()), "Reproducibility Level Distribution", "Number of documents",
        "fig12_repro_levels.png", ylim=max(levels.values()) * 1.15 + 1, rot=0)
    bar(list(det.keys()), list(det.values()), "Reproducibility Indicator Detection Rates", "Detection rate",
        "fig13_repro_indicators.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(lat) + 1), lat, marker="o", ms=2, lw=0.8)
    ax.set_xlabel("Query number"); ax.set_ylabel("Latency (seconds)"); ax.set_title("System Latency Across Queries")
    plt.tight_layout(); fig.savefig(FIG_DIR / "fig14_latency.png", dpi=200); plt.close(fig)


def write_markdown(s):
    def f4(v):
        if isinstance(v, bool) or v is None:
            return str(v)
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, float):
            return f"{v:.4f}"
        if isinstance(v, (tuple, list)) and len(v) == 2:
            return f"[{v[0]:.4f}, {v[1]:.4f}]"
        return str(v)
    L = ["# EG-MASR experiment results", ""]
    if s["environment"]["fake_nli"]:
        L += ["**WARNING: FAKE NLI TEST RUN - NOT VALID RESULTS**", ""]
    L += ["## Environment", ""] + [f"- {k}: {v}" for k, v in s["environment"].items()] + [""]
    L += ["## Dataset", "", "| " + " | ".join(s["dataset"][0].keys()) + " |", "|" + "---|" * len(s["dataset"][0])]
    L += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in s["dataset"]]
    L += ["", f"Corpus size: {s['corpus_size']} abstracts", "", "## Retrieval (test claims)", ""]
    L += [f"- {k}: {f4(v)}" for k, v in s["retrieval"].items()]
    L += ["", f"## Verification - {s['verification_final_system']}", ""]
    L += [f"- {k}: {f4(v)}" for k, v in s["verification_main"].items()]
    for title, key in [("Baselines", "baselines"), ("Ablation", "ablation")]:
        cols = ["Method", "accuracy", "precision_pos", "recall_pos", "f1_pos", "macro_f1", "macro_f1_ci95", "mcc", "predicted_supported"]
        L += ["", f"## {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in s[key]:
            L.append("| " + " | ".join(f4(r.get(c, "")) for c in cols) + " |")
    L += ["", "## Reproducibility", ""] + [f"- {k}: {f4(v)}" for k, v in s["reproducibility"]["summary"].items()]
    L += [f"- level {k}: {v}" for k, v in s["reproducibility"]["levels"].items()]
    L += [f"- detection rate {k}: {f4(v)}" for k, v in s["reproducibility"]["detection_rates"].items()]
    L += ["", "## Efficiency", ""] + [f"- {k}: {f4(v) if v is not None else 'n/a'}" for k, v in s["efficiency"].items()]
    (OUT_DIR / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 10. Manual validation of the reproducibility detector
# ---------------------------------------------------------------------------
def validate_repro(args):
    sheet = OUT_DIR / "repro_annotation_sheet.csv"
    if not sheet.exists():
        sys.exit("Run 'python egmasr.py run' first; it creates outputs/repro_annotation_sheet.csv")
    df = pd.read_csv(sheet)
    from sklearn.metrics import cohen_kappa_score
    rows, agree, total = [], 0, 0
    for k in REPRO_PATTERNS:
        m = pd.to_numeric(df["manual_" + k], errors="coerce")
        ok = m.notna()
        if ok.sum() == 0:
            continue
        a, h = df.loc[ok, "auto_" + k].astype(int), m[ok].astype(int)
        acc = float((a == h).mean())
        kap = float(cohen_kappa_score(h, a)) if len(set(h)) > 1 or len(set(a)) > 1 else float("nan")
        rows.append({"Indicator": k, "Documents": int(ok.sum()), "Accuracy": acc, "Cohen_kappa": kap})
        agree += int((a == h).sum()); total += int(ok.sum())
    if not rows:
        sys.exit("No manual labels found. Fill the manual_* columns with 1 (present) or 0 (absent).")
    out = pd.DataFrame(rows)
    out.loc[len(out)] = {"Indicator": "Overall", "Documents": total, "Accuracy": agree / total, "Cohen_kappa": float("nan")}
    out.to_csv(TAB_DIR / "repro_validation.csv", index=False)
    print(out.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="run the full experiment")
    r.add_argument("--no-nli", action="store_true", help="skip the transformer NLI verifier")
    r.add_argument("--quick", action="store_true", help="small subset for a fast test")
    r.add_argument("--nli-model", default=DEFAULT_NLI)
    sub.add_parser("validate-repro", help="score the manual reproducibility annotations")
    args = ap.parse_args()
    if args.cmd in (None, "run"):
        if args.cmd is None:
            args = ap.parse_args(["run"])
        run(args)
    elif args.cmd == "validate-repro":
        validate_repro(args)


if __name__ == "__main__":
    main()
