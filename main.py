import csv, io, json, os, time, collections
from pathlib import Path
import joblib, numpy as np, pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import train
from train import FEATS, CAT, NUM, COLS
from storage import store

BASE = Path(__file__).parent
ADMIN = os.getenv("ADMIN_PASSWORD", "change-me")
app = FastAPI(title="Network Anomaly Detection")
S = {}
hits = collections.defaultdict(list)


def load():
    if not (BASE / "model" / "model.joblib").exists():
        train.run()
    m = joblib.load(BASE / "model" / "model.joblib")
    S.update(m)
    S["meta"] = json.loads((BASE / "model" / "metrics.json").read_text())


load()


def limit(req, n=60):
    ip = (req.headers.get("x-forwarded-for") or req.client.host).split(",")[0]
    now = time.time()
    hits[ip] = [t for t in hits[ip] if now - t < 60]
    if len(hits[ip]) >= n:
        raise HTTPException(429, "Too many requests, wait a minute.")
    hits[ip].append(now)


def need_admin(t):
    if t != ADMIN:
        raise HTTPException(401, "Wrong admin password")


def fill(rec):
    row = dict(S["info"]["defaults"])
    for k, v in rec.items():
        if k in row and v not in (None, ""):
            row[k] = str(v) if k in CAT else float(v)
    return row


def reasons(row):
    inf, out = S["info"], []
    for c in NUM:
        sd = inf["std"][c]
        if sd > 0:
            out.append((abs(row[c] - inf["mean"][c]) / sd, c))
    out.sort(reverse=True)
    return [{"feature": c, "value": round(row[c], 3), "normal_avg": round(S["info"]["mean"][c], 3), "z": round(z, 1)} for z, c in out[:4]]


def detect(rows):
    df = pd.DataFrame(rows)[FEATS]
    p = S["bin"].predict_proba(df)[:, 1]
    cats = S["cat"].predict(df)
    res = []
    for r, pi, ci in zip(rows, p, cats):
        att = pi >= 0.5
        res.append({"label": "attack" if att else "normal", "probability": round(float(pi), 4),
                    "category": ("unknown" if ci == "normal" else str(ci)) if att else "normal"})
    return res


def save(row, r, cid, source="classify", user_label=None):
    return store.add({"text": json.dumps(row), "pred": r["label"], "prob": r["probability"], "lang": r["category"],
                      "client_id": cid, "user_label": user_label, "source": source})


class Rec(BaseModel):
    record: dict = {}
    line: str = ""
    client_id: str = Field(default="anon", max_length=64)


class Fb(BaseModel):
    id: int
    label: str


class Csv(BaseModel):
    csv_text: str = Field(max_length=6_000_000)
    client_id: str = "anon"


def parse_line(line):
    v = [x.strip() for x in line.strip().split(",")]
    if len(v) < 41:
        raise HTTPException(400, "Need 41 comma-separated values (a KDD record).")
    return dict(zip(FEATS, v[:41]))


def parse_csv(text, need_label=False):
    df = pd.read_csv(io.StringIO(text), header=None if not text.lstrip().startswith("duration") else 0)
    if df.shape[1] < 41:
        raise HTTPException(400, "CSV must have 41 feature columns (KDD format), optional 42nd label column.")
    labels = df.iloc[:, 41].astype(str).str.strip().str.rstrip(".").tolist() if df.shape[1] > 41 else [None] * len(df)
    df = df.iloc[:, :41]
    df.columns = FEATS
    if need_label and labels[0] is None:
        raise HTTPException(400, "Labeled CSV needs a 42nd column (normal / attack name).")
    return df.to_dict("records"), labels


@app.post("/api/detect")
def api_detect(r: Rec, req: Request):
    limit(req)
    try:
        row = fill(parse_line(r.line) if r.line.strip() else r.record)
    except (ValueError, TypeError):
        raise HTTPException(400, "Invalid number in record.")
    res = detect([row])[0]
    res["id"] = save(row, res, r.client_id)
    res["reasons"] = reasons(row)
    res["model"] = S["meta"]["best_model"]
    return res


@app.post("/api/batch")
def api_batch(c: Csv, req: Request):
    limit(req, 10)
    rows, _ = parse_csv(c.csv_text)
    rows = [fill(r) for r in rows[:2000]]
    res = detect(rows)
    for r, x in list(zip(rows, res))[:500]:
        save(r, x, c.client_id, "batch")
    cats = collections.Counter(x["category"] for x in res)
    return {"total": len(res), "attacks": sum(x["label"] == "attack" for x in res), "by_category": dict(cats),
            "rows": [{"row": i + 1, "proto": rows[i]["protocol_type"], "service": rows[i]["service"], **res[i]} for i in range(min(200, len(res)))]}


@app.post("/api/contribute_csv")
def contribute(c: Csv, req: Request):
    limit(req, 10)
    rows, labels = parse_csv(c.csv_text, True)
    n = 0
    for r, l in list(zip(rows, labels))[:5000]:
        row = fill(r)
        save(row, {"label": "normal" if l == "normal" else "attack", "probability": 1.0, "category": train.ATTACK_MAP.get(l, "other")}, c.client_id, "contribute", l)
        n += 1
    return {"saved": n}


@app.get("/api/sample")
def sample(kind: str = "normal", cat: str = ""):
    import random
    if kind == "normal":
        return random.choice(S["info"]["samples"]["normal"])
    pool = [s for s in S["info"]["samples"]["attack"] if not cat or s["cat"] == cat]
    return random.choice(pool)


@app.get("/api/history")
def history(client_id: str):
    out = []
    for r in store.history(client_id, 30):
        d = json.loads(r["text"])
        out.append({"id": r["id"], "ts": r["ts"], "pred": r["pred"], "prob": r["prob"], "category": r["lang"],
                    "desc": f'{d.get("protocol_type")}/{d.get("service")}/{d.get("flag")} src={d.get("src_bytes")} dst={d.get("dst_bytes")}'})
    return out


@app.get("/api/stats")
def stats():
    rows = [r for r in store.all() if r["source"] in ("classify", "batch")]
    a = [r for r in rows if r["pred"] == "attack"]
    return {"total": len(rows), "attacks": len(a), "normal": len(rows) - len(a), "by_category": dict(collections.Counter(r["lang"] for r in a))}


@app.post("/api/feedback")
def feedback(f: Fb, req: Request):
    limit(req)
    if f.label not in ("attack", "normal"):
        raise HTTPException(400, "label must be attack or normal")
    store.set_label(f.id, f.label)
    return {"ok": True}


@app.get("/api/models")
def models():
    return S["meta"]


@app.get("/api/admin/summary")
def summary(x_admin_token: str = Header("")):
    need_admin(x_admin_token)
    rows = store.all()
    lab = [r for r in rows if r.get("user_label")]
    return {"storage": store.name, "total_records": len(rows), "labeled": len(lab),
            "contributed": sum(r["source"] == "contribute" for r in rows), "batch_rows": sum(r["source"] == "batch" for r in rows),
            "feedback_disagreements": sum(r["source"] == "classify" and r["user_label"] != r["pred"] for r in lab),
            "model": S["meta"]["best_model"], "trained_at": S["meta"]["trained_at"], "n_train": S["meta"]["n_samples"]}


@app.get("/api/admin/export")
def export(fmt: str = "csv", x_admin_token: str = Header("")):
    need_admin(x_admin_token)
    out = []
    for r in store.all():
        d = json.loads(r["text"])
        out.append({"id": r["id"], "ts": r["ts"], "source": r["source"], "prediction": r["pred"], "probability": r["prob"],
                    "category": r["lang"], "user_label": r["user_label"], "client_id": r["client_id"], **d})
    if fmt == "json":
        return Response(json.dumps(out), media_type="application/json", headers={"Content-Disposition": "attachment; filename=traffic_data.json"})
    o = io.StringIO()
    w = csv.DictWriter(o, fieldnames=list(out[0].keys()) if out else ["id"])
    w.writeheader()
    w.writerows(out)
    return Response(o.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=traffic_data.csv"})


@app.post("/api/admin/retrain")
def retrain(x_admin_token: str = Header("")):
    need_admin(x_admin_token)
    ex = []
    for r in store.all():
        l = r.get("user_label")
        if l:
            ex.append({**json.loads(r["text"]), "label": l})
    train.run(pd.DataFrame(ex) if ex else None)
    load()
    return {"ok": True, "added_samples": len(ex), "best_model": S["meta"]["best_model"]}


@app.get("/admin")
def admin_page():
    return FileResponse(BASE / "static" / "admin.html")


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
