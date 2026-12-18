"""Network anomaly detection: compares 6 models (paper-style), picks best by CV F1."""
import json, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC

BASE, SEED = Path(__file__).parent, 42
FEATS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
         "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
         "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count", "srv_count",
         "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
         "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
         "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
         "dst_host_rerror_rate", "dst_host_srv_rerror_rate"]
COLS = FEATS + ["label"]
CAT = ["protocol_type", "service", "flag"]
NUM = [c for c in FEATS if c not in CAT]
G = {"dos": "back land neptune pod smurf teardrop apache2 mailbomb processtable udpstorm",
     "probe": "ipsweep nmap portsweep satan mscan saint",
     "r2l": "ftp_write guess_passwd imap multihop phf spy warezclient warezmaster sendmail named snmpgetattack snmpguess xlock xsnoop worm",
     "u2r": "buffer_overflow loadmodule perl rootkit ps sqlattack xterm"}
ATTACK_MAP = {a: k for k, v in G.items() for a in v.split()}


def load_data():
    fs = [f for f in (BASE / "data").glob("*") if "kdd" in f.name.lower() and f.suffix in (".gz", ".csv", ".data")]
    if not fs:
        raise SystemExit("Put kddcup.data_10_percent.gz inside the data/ folder")
    f = sorted(fs, key=lambda x: "10_percent" not in x.name)[0]
    print("Using data file:", f.name)
    first = str(pd.read_csv(f, nrows=1, header=None).iloc[0, 0])
    df = pd.read_csv(f, header=0 if first == "duration" else None)
    df = df.iloc[:, :42]
    df.columns = COLS
    df["label"] = df["label"].astype(str).str.strip().str.rstrip(".")
    return df


from sklearn.base import BaseEstimator, ClassifierMixin


class IFWrap(ClassifierMixin, BaseEstimator):
    """Unsupervised Isolation Forest: learns only from NORMAL traffic, flags what looks different."""
    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.m = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(X[np.asarray(y) == 0])
        self.thr = np.percentile(-self.m.score_samples(X[np.asarray(y) == 0]), 95)
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-(-self.m.score_samples(X) - self.thr) * 25))
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def pre():
    return ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
                              ("n", StandardScaler(), NUM)])


def models():
    return {"Logistic Regression": lambda: LogisticRegression(max_iter=1000),
            "Naive Bayes": lambda: GaussianNB(),
            "Linear SVM": lambda: CalibratedClassifierCV(LinearSVC(dual=False), cv=3),
            "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
            "Gradient Boosting": lambda: HistGradientBoostingClassifier(random_state=SEED),
            "Isolation Forest (unsupervised)": lambda: IFWrap()}


def score(y, p):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    try:
        auc = roc_auc_score(y, p)
    except ValueError:
        auc = float("nan")
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "fpr": fp / max(1, fp + tn), "auc": auc}


def run(extra=None):
    df = load_data()
    if extra is not None and len(extra):
        df = pd.concat([df, extra[COLS]], ignore_index=True)
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df = df.drop_duplicates().reset_index(drop=True)
    df["y"] = (df["label"] != "normal").astype(int)
    df["cat"] = df["label"].map(lambda l: "normal" if l == "normal" else ATTACK_MAP.get(l, "other"))
    rs = np.random.RandomState(SEED)
    cv_df = df.iloc[rs.choice(len(df), min(len(df), 30000), replace=False)].reset_index(drop=True)
    X, y = cv_df[FEATS], cv_df["y"].values
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, best, bf = [], None, -1
    for name, mk in models().items():
        t0, sc = time.time(), []
        for tr, te in skf.split(X, y):
            m = Pipeline([("pre", pre()), ("m", mk())]).fit(X.iloc[tr], y[tr])
            sc.append(score(y[te], m.predict_proba(X.iloc[te])[:, 1]))
        row = {"model": name, "train_seconds": round(time.time() - t0, 1)}
        for k in sc[0]:
            row[k] = round(float(np.nanmean([s[k] for s in sc])), 4)
        row["f1_std"] = round(float(np.std([s["f1"] for s in sc])), 4)
        rows.append(row)
        print(row)
        if row["f1"] > bf:
            bf, best = row["f1"], name
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    hp = Pipeline([("pre", pre()), ("m", models()[best]())]).fit(Xa, ya).predict_proba(Xb)[:, 1]
    cm = confusion_matrix(yb, (hp >= 0.5).astype(int)).tolist()
    fit_df = df.iloc[rs.choice(len(df), min(len(df), 120000), replace=False)]
    binm = Pipeline([("pre", pre()), ("m", models()[best]())]).fit(fit_df[FEATS], fit_df["y"].values)
    catm = Pipeline([("pre", pre()), ("m", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED))]).fit(fit_df[FEATS], fit_df["cat"])
    nrm = df[df["y"] == 0]
    info = {"defaults": {**{c: float(nrm[c].median()) for c in NUM}, **{c: str(nrm[c].mode()[0]) for c in CAT}},
            "mean": {c: float(nrm[c].mean()) for c in NUM}, "std": {c: float(nrm[c].std() or 0) for c in NUM},
            "cat_values": {c: sorted(df[c].astype(str).unique().tolist()) for c in CAT},
            "samples": {"normal": nrm.sample(min(30, len(nrm)), random_state=1)[FEATS].to_dict("records"),
                        "attack": pd.concat([g.sample(min(8, len(g)), random_state=1) for _, g in df[df["y"] == 1].groupby("cat")])[FEATS + ["cat"]].to_dict("records")}}
    (BASE / "model").mkdir(exist_ok=True)
    joblib.dump({"bin": binm, "cat": catm, "info": info}, BASE / "model" / "model.joblib")
    meta = {"best_model": best, "n_samples": int(len(df)), "n_attack": int(df["y"].sum()), "n_normal": int((1 - df["y"]).sum()),
            "attack_types": df[df["y"] == 1]["cat"].value_counts().to_dict(), "cv_folds": 5, "cv_sample": int(len(cv_df)),
            "comparison": rows, "holdout_confusion_matrix": cm, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (BASE / "model" / "metrics.json").write_text(json.dumps(meta, indent=2))
    print("BEST:", best)
    return meta


if __name__ == "__main__":
    import train as _t
    _t.run()
