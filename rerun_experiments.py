"""
Re-run of the AIOps-HDBSCAN experiments (addresses the peer-review comments).

Usage (Google Colab):
    !pip install -q hdbscan scikit-learn scipy pandas numpy matplotlib statsmodels xgboost
    !python rerun_experiments.py --csv /content/travistorrent.csv --out results

Quick self-test on simulated data (no download needed):
    !python rerun_experiments.py --simulate --out results_sim --n_boot 3 --seeds 3

Outputs (CSV files in --out):
    T1_clustering_post_vs_pre.csv   internal metrics, cluster counts, noise, runtime (mean over seeds, +/- SD)
    T2_seed_wilcoxon.csv            Wilcoxon (stochastic algorithms only) + Benjamini-Hochberg
    T3_bootstrap_silhouette.csv     bootstrap mean and 95% CI of Silhouette, all algorithms
    T4_operational_validation.csv   cluster x outcome table, chi-square, Cramer's V (HDBSCAN, POST features)
    T5_fri_heldout.csv              FRI evaluation on the held-out split (cluster-level and per-build)
    T6_supervised_baselines.csv     RF / XGBoost on PRE and POST features, same split
"""
import argparse, os, time, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.cluster import KMeans, MiniBatchKMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score, adjusted_rand_score,
                             normalized_mutual_info_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef, confusion_matrix,
                             average_precision_score, roc_auc_score)
import hdbscan
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--csv"); ap.add_argument("--simulate", action="store_true")
ap.add_argument("--out", default="results"); ap.add_argument("--n", type=int, default=10000)
ap.add_argument("--n_fail", type=int, default=6611, help="failed builds in the sample (as in the paper)")
ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--n_boot", type=int, default=30)
ap.add_argument("--target_precision", type=float, default=0.85, help="used to calibrate tau on TRAIN")
ap.add_argument("--min_cluster_size", type=int, default=50)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
RNG = np.random.RandomState(42)

POST = ["tr_duration", "gh_diff_files_modified", "tr_log_num_tests_failed",
        "tr_log_num_tests_ok", "tr_log_testduration"]          # as in the paper (4 of 5 are post-execution)
PRE_CANDIDATES = ["gh_diff_files_modified", "gh_diff_src_churn", "gh_diff_test_churn",
                  "gh_num_commits_in_push", "gh_team_size", "gh_is_pr", "gh_sloc",
                  "gh_test_lines_per_kloc", "gh_num_pr_comments", "prev_fail", "roll_fail_rate"]

# ------------------------------------------------------------------ data
def simulate(n=40000, n_proj=200):
    r = np.random.RandomState(0)
    proj = r.randint(0, n_proj, n)
    t = pd.to_datetime("2014-01-01") + pd.to_timedelta(np.sort(r.randint(0, 3*365*86400, n)), unit="s")
    files = r.poisson(4, n); churn = r.exponential(80, n)
    pbias = r.normal(0, 1, n_proj)[proj]
    z = -0.3 + 0.08*files + 0.004*churn + pbias
    fail = (r.rand(n) < 1/(1+np.exp(-z))).astype(int)
    dur = np.where(fail == 1, r.lognormal(8.6, .6, n), r.lognormal(7.8, .6, n))
    return pd.DataFrame(dict(tr_build_id=np.arange(n), gh_project_name=proj, gh_build_started_at=t,
        tr_status=np.where(fail == 1, "failed", "passed"), tr_duration=dur, gh_diff_files_modified=files,
        gh_diff_src_churn=churn, gh_diff_test_churn=churn*.3, gh_num_commits_in_push=r.poisson(2, n)+1,
        gh_team_size=r.randint(1, 30, n)[proj % 30], gh_is_pr=r.randint(0, 2, n), gh_sloc=r.randint(1000, 90000, n),
        gh_test_lines_per_kloc=r.uniform(0, 900, n), gh_num_pr_comments=r.poisson(1, n),
        tr_log_num_tests_failed=np.where(fail == 1, r.poisson(.3, n), r.poisson(.02, n)),
        tr_log_num_tests_ok=r.poisson(150, n), tr_log_testduration=dur*.4))

if args.simulate:
    df = simulate()
else:
    df = pd.read_csv(args.csv, low_memory=False)

# build-level table (TravisTorrent has one row per job) -> one row per build
df = df.drop_duplicates("tr_build_id").copy()
df = df[df["tr_status"].isin(["passed", "failed", "errored"])]
df["y"] = (df["tr_status"] != "passed").astype(int)             # 1 = failed/errored
df["t"] = pd.to_datetime(df["gh_build_started_at"], errors="coerce")
df = df.dropna(subset=["t"]).sort_values(["gh_project_name", "t"])
if "gh_is_pr" in df: df["gh_is_pr"] = df["gh_is_pr"].astype(float)
# history features: use ONLY earlier builds of the same project (shift(1) prevents leakage)
g = df.groupby("gh_project_name")["y"]
df["prev_fail"] = g.shift(1)
df["roll_fail_rate"] = g.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
PRE = [c for c in PRE_CANDIDATES if c in df.columns]
print("PRE-build features used:", PRE)
print("POST (paper) features:", POST)

# stratified sample with the same class counts as the paper (falls back to the available maximum)
f = df[df.y == 1]; s = df[df.y == 0]
nf = min(args.n_fail, len(f)); ns = min(args.n - nf, len(s))
samp = pd.concat([f.sample(nf, random_state=1), s.sample(ns, random_state=1)]).sort_values("t").reset_index(drop=True)
print("sample:", len(samp), "failed:", int(samp.y.sum()))

# CHRONOLOGICAL 70/30 split (oldest 70% = train, newest 30% = held-out)
cut = int(0.7*len(samp)); train, test = samp.iloc[:cut].copy(), samp.iloc[cut:].copy()

# ------------------------------------------------------------------ preprocessing (fit on train only)
class Prep:
    def __init__(self, cols, pca=3): self.cols, self.pca = cols, pca
    def fit(self, d):
        X = d[self.cols].astype(float)
        self.med = X.median(); X = X.fillna(self.med)
        self.hi = X.quantile(.99); X = X.clip(upper=self.hi, axis=1)
        self.sc = StandardScaler().fit(X)
        k = min(self.pca, len(self.cols)); self.p = PCA(k, random_state=0).fit(self.sc.transform(X)); return self
    def transform(self, d):
        X = d[self.cols].astype(float).fillna(self.med).clip(upper=self.hi, axis=1)
        return self.p.transform(self.sc.transform(X))

# ------------------------------------------------------------------ clustering helpers
def run_alg(name, X, seed, k=2):
    t0 = time.perf_counter()
    if name == "K-Means": lab = KMeans(k, n_init=10, random_state=seed).fit_predict(X)
    elif name == "Mini-Batch K-Means": lab = MiniBatchKMeans(k, n_init=10, random_state=seed, batch_size=1024).fit_predict(X)
    elif name == "GMM": lab = GaussianMixture(k, covariance_type="full", random_state=seed).fit_predict(X)
    elif name == "DBSCAN": lab = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)
    elif name == "HDBSCAN": lab = hdbscan.HDBSCAN(min_cluster_size=args.min_cluster_size).fit_predict(X)
    elif name == "Isolation Forest":
        lab = np.where(IsolationForest(contamination=0.2, random_state=seed).fit_predict(X) == -1, 1, 0)
    return lab, time.perf_counter() - t0
STOCH = ["K-Means", "Mini-Batch K-Means", "GMM", "Isolation Forest"]
DET = ["DBSCAN", "HDBSCAN"]
ALGS = STOCH[:3] + DET + STOCH[3:]

def metrics(X, lab, y=None):
    """Noise (-1) is EXCLUDED from Silhouette/DBI; the noise fraction is reported separately."""
    m = lab != -1; ks = np.unique(lab[m])
    out = dict(n_clusters=len(ks), noise_frac=1 - m.mean(), silhouette=np.nan, dbi=np.nan)
    if len(ks) >= 2 and m.sum() > len(ks):
        out["silhouette"] = silhouette_score(X[m], lab[m]); out["dbi"] = davies_bouldin_score(X[m], lab[m])
    if y is not None:
        out["ARI_vs_outcome"] = adjusted_rand_score(y, lab); out["NMI_vs_outcome"] = normalized_mutual_info_score(y, lab)
    return out

# ------------------------------------------------------------------ T1: clustering, POST vs PRE (full sample)
rows, seedscores = [], {}
for fs_name, cols in (("POST (paper)", POST), ("PRE-build only", PRE)):
    X = Prep(cols).fit(samp).transform(samp); y = samp.y.values
    for a in ALGS:
        reps = args.seeds if a in STOCH else 1
        res = []
        for sd in range(reps):
            try:
                lab, rt = run_alg(a, X, sd); r = metrics(X, lab, y); r["runtime_s"] = rt; res.append(r)
            except Exception as e:
                print("FAILED", a, fs_name, e); res.append(dict(silhouette=np.nan, dbi=np.nan, runtime_s=np.nan))
        R = pd.DataFrame(res); seedscores[(fs_name, a)] = R["silhouette"].values
        row = dict(features=fs_name, algorithm=a, n_seeds=reps)
        for c in R.columns:
            row[c] = R[c].mean(); row[c + "_sd"] = R[c].std(ddof=1) if reps > 1 else 0.0
        rows.append(row)
        print(fs_name, a, "sil=%.4f" % row["silhouette"], "clusters=%s" % row.get("n_clusters"), "noise=%.3f" % row.get("noise_frac", np.nan))
pd.DataFrame(rows).round(4).to_csv(f"{args.out}/T1_clustering_post_vs_pre.csv", index=False)

# ------------------------------------------------------------------ T2: Wilcoxon over seeds, stochastic algorithms only + BH
from statsmodels.stats.multitest import multipletests
wr = []
for fs_name in ("POST (paper)", "PRE-build only"):
    pairs = [(a, b) for i, a in enumerate(STOCH) for b in STOCH[i+1:]]
    pv, stt = [], []
    for a, b in pairs:
        x, z = seedscores[(fs_name, a)], seedscores[(fs_name, b)]
        ok = ~np.isnan(x) & ~np.isnan(z)
        d = x[ok] - z[ok]
        if len(d) < 6 or np.allclose(d, 0): pv.append(np.nan); stt.append(np.nan); continue
        w = stats.wilcoxon(x[ok], z[ok]); pv.append(w.pvalue); stt.append(w.statistic)
    pv_a = np.array(pv, float); okp = ~np.isnan(pv_a); adj = np.full(len(pv_a), np.nan)
    if okp.any(): adj[okp] = multipletests(pv_a[okp], method="fdr_bh")[1]
    for (a, b), p_, s_, q in zip(pairs, pv, stt, adj):
        wr.append(dict(features=fs_name, A=a, B=b, W=s_, p=p_, p_BH=q))
pd.DataFrame(wr).round(5).to_csv(f"{args.out}/T2_seed_wilcoxon.csv", index=False)

# ------------------------------------------------------------------ T3: bootstrap of Silhouette (all algorithms, POST and PRE)
br = []
for fs_name, cols in (("POST (paper)", POST), ("PRE-build only", PRE)):
    for a in ALGS:
        vals = []
        for b in range(args.n_boot):
            bs = samp.sample(frac=0.5, replace=True, random_state=1000 + b)
            Xb = Prep(cols).fit(bs).transform(bs)
            try:
                lab, _ = run_alg(a, Xb, b); vals.append(metrics(Xb, lab)["silhouette"])
            except Exception: vals.append(np.nan)
        v = np.array(vals, float); v = v[~np.isnan(v)]
        br.append(dict(features=fs_name, algorithm=a, n_valid=len(v),
                       mean=v.mean() if len(v) else np.nan,
                       ci_low=np.percentile(v, 2.5) if len(v) else np.nan,
                       ci_high=np.percentile(v, 97.5) if len(v) else np.nan))
        print("bootstrap", fs_name, a, br[-1]["mean"])
pd.DataFrame(br).round(4).to_csv(f"{args.out}/T3_bootstrap_silhouette.csv", index=False)

# ------------------------------------------------------------------ T4/T5: HDBSCAN operational validation + FRI (train -> held-out)
def evaluate_flags(y, flag, score=None):
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    out = dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=precision_score(y, flag, zero_division=0),
               recall=recall_score(y, flag, zero_division=0), f1=f1_score(y, flag, zero_division=0),
               mcc=matthews_corrcoef(y, flag) if len(set(flag)) > 1 else 0.0)
    if score is not None and len(set(y)) > 1:
        out["PR_AUC"] = average_precision_score(y, score); out["ROC_AUC"] = roc_auc_score(y, score)
    return out

for fs_name, cols in (("POST (paper)", POST), ("PRE-build only", PRE)):
    prep = Prep(cols).fit(train)
    Xtr, Xte = prep.transform(train), prep.transform(test)
    clu = hdbscan.HDBSCAN(min_cluster_size=args.min_cluster_size, prediction_data=True).fit(Xtr)
    ltr = clu.labels_
    lte, _ = hdbscan.approximate_predict(clu, Xte)                  # assign held-out builds to train clusters
    d0 = train["tr_duration"].mean() if "tr_duration" in train else 1.0   # baseline duration (train mean)
    stat = {}
    for c in np.unique(ltr[ltr != -1]):
        mk = ltr == c
        stat[c] = dict(f=train.y.values[mk].mean(), dbar=train["tr_duration"].values[mk].mean() if "tr_duration" in train else 1.0, n=int(mk.sum()))
    if fs_name == "POST (paper)":                                   # T4: cluster x outcome (train, then chi-square)
        ct = pd.crosstab(ltr, train.y.values); ct.columns = ["success", "failure"]
        out = ct.copy(); out["failure_rate"] = out["failure"] / out.sum(axis=1)
        if ct.shape[0] >= 2 and (ct.drop(index=-1, errors="ignore").shape[0] >= 2):
            c2 = ct.drop(index=-1, errors="ignore")[["success", "failure"]].values
            chi, p, dof, _ = stats.chi2_contingency(c2, correction=False)
            out.loc["chi2", ["success"]] = chi; out.loc["p", ["success"]] = p; out.loc["dof", ["success"]] = dof
            out.loc["cramers_V", ["success"]] = np.sqrt(chi / c2.sum() / (min(c2.shape) - 1))
        out.round(4).to_csv(f"{args.out}/T4_operational_validation.csv")
    fri_c = {c: s["f"] * s["dbar"] / d0 for c, s in stat.items()}   # cluster-level FRI (Eq. 13)
    def fri_cluster(lab): return np.array([fri_c.get(c, 0.0) for c in lab])      # noise -> 0 (not flagged)
    def fri_build(lab, d): return np.array([stat[c]["f"] * dd / d0 if c in stat else 0.0 for c, dd in zip(lab, d)])
    variants = {"cluster-level FRI": (fri_cluster(ltr), fri_cluster(lte)),
                "per-build FRI": (fri_build(ltr, train["tr_duration"].values if "tr_duration" in train else np.ones(len(train))),
                                  fri_build(lte, test["tr_duration"].values if "tr_duration" in test else np.ones(len(test))))}
    res = []
    for vn, (str_, ste) in variants.items():
        # calibrate tau on TRAIN: smallest threshold reaching the target precision (else best-F1)
        cands = np.unique(str_[str_ > 0]); tau, best = None, -1
        for t_ in cands:
            fl = (str_ >= t_).astype(int)
            if fl.sum() == 0: continue
            pr = precision_score(train.y.values, fl, zero_division=0)
            if pr >= args.target_precision: tau = t_; break
            f1_ = f1_score(train.y.values, fl, zero_division=0)
            if f1_ > best: best, tau_f1 = f1_, t_
        if tau is None: tau = tau_f1 if best >= 0 else np.inf
        r = evaluate_flags(test.y.values, (ste >= tau).astype(int), ste)
        r.update(features=fs_name, variant=vn, tau=tau, n_clusters_train=len(stat),
                 noise_frac_test=float((lte == -1).mean()), n_test=len(test))
        res.append(r)
    path = f"{args.out}/T5_fri_heldout.csv"
    pd.DataFrame(res).round(4).to_csv(path, mode="a", header=not os.path.exists(path), index=False)

# ------------------------------------------------------------------ T6: supervised baselines (same chronological split)
try:
    from xgboost import XGBClassifier
    models = {"RandomForest": lambda: RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=0),
              "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=5, learning_rate=.1, eval_metric="logloss", random_state=0)}
except Exception:
    from sklearn.ensemble import GradientBoostingClassifier
    models = {"RandomForest": lambda: RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=0),
              "GradientBoosting": lambda: GradientBoostingClassifier(random_state=0)}
sr = []
for fs_name, cols in (("POST (paper)", POST), ("PRE-build only", PRE)):
    med = train[cols].median()
    Xa, Xb = train[cols].fillna(med).values, test[cols].fillna(med).values
    for mn, mk in models.items():
        m = mk().fit(Xa, train.y.values); pr = m.predict_proba(Xb)[:, 1]
        r = evaluate_flags(test.y.values, (pr >= .5).astype(int), pr); r.update(features=fs_name, model=mn); sr.append(r)
pd.DataFrame(sr).round(4).to_csv(f"{args.out}/T6_supervised_baselines.csv", index=False)
print("\nDone. Tables written to", args.out)
