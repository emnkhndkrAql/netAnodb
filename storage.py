"""Stores classified/contributed messages. Supabase if configured, else SQLite."""
import os, sqlite3, time, threading
from pathlib import Path
import requests

SUPA_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPA_KEY = os.getenv("SUPABASE_KEY", "")
FIELDS = ["id", "ts", "text", "pred", "prob", "lang", "client_id", "user_label", "source"]


class SQLiteStore:
    name = "sqlite"

    def __init__(self):
        d = Path(__file__).parent / "store"
        d.mkdir(exist_ok=True)
        self.c = sqlite3.connect(d / "records.db", check_same_thread=False)
        self.c.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.c.execute("""CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, text TEXT,
            pred TEXT, prob REAL, lang TEXT, client_id TEXT, user_label TEXT, source TEXT)""")
        self.c.commit()

    def add(self, r):
        with self.lock:
            cur = self.c.execute("INSERT INTO records(ts,text,pred,prob,lang,client_id,user_label,source) VALUES(?,?,?,?,?,?,?,?)",
                                 (time.time(), r["text"], r["pred"], r["prob"], r["lang"], r["client_id"], r.get("user_label"), r["source"]))
            self.c.commit()
            return cur.lastrowid

    def _q(self, sql, a=()):
        with self.lock:
            return [dict(x) for x in self.c.execute(sql, a).fetchall()]

    def history(self, cid, n):
        return self._q("SELECT * FROM records WHERE client_id=? AND source='classify' ORDER BY id DESC LIMIT ?", (cid, n))

    def all(self):
        return self._q("SELECT * FROM records ORDER BY id")

    def set_label(self, i, label):
        with self.lock:
            self.c.execute("UPDATE records SET user_label=? WHERE id=?", (label, i))
            self.c.commit()


class SupaStore:
    name = "supabase"

    def __init__(self):
        self.h = {"apikey": SUPA_KEY, "Authorization": "Bearer " + SUPA_KEY, "Content-Type": "application/json"}
        self.u = SUPA_URL + "/rest/v1/records"

    def add(self, r):
        d = {k: r.get(k) for k in ["text", "pred", "prob", "lang", "client_id", "user_label", "source"]}
        d["ts"] = time.time()
        x = requests.post(self.u, json=d, headers={**self.h, "Prefer": "return=representation"}, timeout=15)
        x.raise_for_status()
        return x.json()[0]["id"]

    def history(self, cid, n):
        x = requests.get(self.u, headers=self.h, timeout=15,
                         params={"client_id": "eq." + cid, "source": "eq.classify", "order": "id.desc", "limit": n})
        x.raise_for_status()
        return x.json()

    def all(self):
        out, off = [], 0
        while True:
            x = requests.get(self.u, headers=self.h, timeout=30, params={"order": "id.asc", "limit": 1000, "offset": off})
            x.raise_for_status()
            b = x.json()
            out += b
            if len(b) < 1000:
                return out
            off += 1000

    def set_label(self, i, label):
        requests.patch(self.u, headers=self.h, params={"id": "eq." + str(i)}, json={"user_label": label}, timeout=15).raise_for_status()


store = SupaStore() if (SUPA_URL and SUPA_KEY) else SQLiteStore()
