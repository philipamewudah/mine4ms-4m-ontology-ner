"""Local UMLS index (SQLite) built once from MRCONSO.RRF and MRSTY.RRF.

    mine4ms ontology-index-umls --meta-dir <UMLS release>/META

Keeps English, non-suppressed strings from the configured source vocabularies, for concepts whose
semantic types fall in at least one M's allowed set. Retrieval: exact normalized match first, then
SQLite FTS5 (BM25) over the strings; LIKE if FTS5 is unavailable (recorded in the index report).

Also stored when the files are present: definitions (MRDEF.RRF) and RxNorm term types and
ingredient/brand/form relations (MRREL.RRF), used to normalize drug products to ingredients.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from collections import defaultdict
from pathlib import Path

from .normalize import norm

log = logging.getLogger(__name__)
STOP = {"of", "the", "a", "an", "and", "or", "to", "in", "on", "for", "with", "at", "by", "is", "was", "be"}
SAB_PRIORITY = ["SNOMEDCT_US", "RXNORM", "LNC", "MSH", "MTH"]
DEF_PRIORITY = ["MSH", "NCI", "CSP", "SNOMEDCT_US", "HPO", "MEDLINEPLUS", "MTH"]
HIER_SABS = {"SNOMEDCT_US", "MSH", "ATC"}
MEDRT_RELAS = {"may_treat", "may_be_treated_by", "may_prevent", "may_be_prevented_by", "induces", "induced_by"}
LABEL_SAB_ORDER = ["SNOMEDCT_US", "MSH", "RXNORM", "ATC", "MTH"]   # never LNC for labels
RX_RELAS = {"has_ingredient", "ingredient_of", "tradename_of", "has_tradename", "consists_of", "constitutes",
            "has_ingredients", "ingredients_of", "has_precise_ingredient", "precise_ingredient_of", "form_of",
            "has_form", "has_part", "part_of"}


def _has_fts5(con) -> bool:
    try:
        con.execute("CREATE VIRTUAL TABLE IF NOT EXISTS _t USING fts5(x)")
        con.execute("DROP TABLE _t")
        return True
    except sqlite3.OperationalError:
        return False


def build_index(meta_dir: str | Path, db_path: str | Path, sources: list[str], m_types: dict[str, list[str]]) -> dict:
    meta = Path(meta_dir)
    conso, sty = meta / "MRCONSO.RRF", meta / "MRSTY.RRF"
    for f in (conso, sty):
        if not f.exists():
            raise SystemExit(f"{f} not found; pass the UMLS release's META folder")
    allowed = {t for ts in m_types.values() for t in ts}
    tuis: dict[str, set[str]] = defaultdict(set)
    with open(sty, encoding="utf-8") as fh:
        for line in fh:
            p = line.split("|")
            tuis[p[0]].add(p[1])
    keep = {c for c, ts in tuis.items() if ts & allowed}
    log.info("%d of %d CUIs have a semantic type allowed for some M", len(keep), len(tuis))
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    fts = _has_fts5(con)
    con.execute("CREATE TABLE concept (cui TEXT PRIMARY KEY, pref TEXT, tuis TEXT, codes TEXT)")
    con.execute("CREATE TABLE str (norm TEXT, str TEXT, cui TEXT, sab TEXT)")
    if fts:
        con.execute("CREATE VIRTUAL TABLE str_fts USING fts5(norm, cui UNINDEXED, tokenize='unicode61')")
    srcs = set(sources)
    pref: dict[str, tuple[int, str]] = {}
    codes: dict[str, dict[str, str]] = defaultdict(dict)
    rxtty: dict[str, set[str]] = defaultdict(set)
    batch, n = [], 0
    with open(conso, encoding="utf-8") as fh:
        for line in fh:
            p = line.split("|")
            cui, lat, ts, stt, ispref, sab, tty, code, s, supp = p[0], p[1], p[2], p[4], p[6], p[11], p[12], p[13], p[14], p[16]
            if lat != "ENG" or supp != "N" or sab not in srcs or cui not in keep:
                continue
            rank = (0 if (ts == "P" and stt == "PF" and ispref == "Y") else 1) * 10 + \
                   (SAB_PRIORITY.index(sab) if sab in SAB_PRIORITY else 9)
            if cui not in pref or rank < pref[cui][0]:
                pref[cui] = (rank, s)
            if sab != "MTH":
                codes[cui].setdefault(sab, code)
            if sab == "RXNORM":
                rxtty[cui].add(tty)
            ns = norm(s)
            if ns:
                batch.append((ns, s, cui, sab))
            if len(batch) >= 50000:
                con.executemany("INSERT INTO str VALUES (?,?,?,?)", batch)
                n += len(batch)
                batch = []
    con.executemany("INSERT INTO str VALUES (?,?,?,?)", batch)
    n += len(batch)
    con.execute("CREATE INDEX str_norm ON str(norm)")
    if fts:
        con.execute("INSERT INTO str_fts SELECT DISTINCT norm, cui FROM str")
    con.executemany("INSERT INTO concept VALUES (?,?,?,?)",
                    [(c, pref[c][1], ",".join(sorted(tuis[c])), json.dumps(codes.get(c, {}))) for c in pref])
    con.execute("CREATE TABLE rxtty (cui TEXT, tty TEXT)")
    con.executemany("INSERT INTO rxtty VALUES (?,?)", [(c, t) for c, ts in rxtty.items() for t in ts])
    con.execute("CREATE INDEX rxtty_cui ON rxtty(cui)")
    n_def = n_rel = 0
    con.execute("CREATE TABLE def (cui TEXT, sab TEXT, def TEXT)")
    if (meta / "MRDEF.RRF").exists():
        rows = []
        with open(meta / "MRDEF.RRF", encoding="utf-8") as fh:
            for line in fh:
                p = line.split("|")
                if p[0] in pref and p[6] == "N":
                    rows.append((p[0], p[4], p[5]))
        con.executemany("INSERT INTO def VALUES (?,?,?)", rows)
        n_def = len(rows)
    con.execute("CREATE INDEX def_cui ON def(cui)")
    con.execute("CREATE TABLE rxrel (cui1 TEXT, cui2 TEXT, rela TEXT)")
    if (meta / "MRREL.RRF").exists():
        rows = []
        with open(meta / "MRREL.RRF", encoding="utf-8") as fh:
            for line in fh:
                p = line.split("|")
                if p[10] == "RXNORM" and p[7] in RX_RELAS and p[14] == "N" and p[0] != p[4]:
                    rows.append((p[0], p[4], p[7]))
                    if len(rows) >= 100000:
                        con.executemany("INSERT INTO rxrel VALUES (?,?,?)", rows)
                        n_rel += len(rows)
                        rows = []
        con.executemany("INSERT INTO rxrel VALUES (?,?,?)", rows)
        n_rel += len(rows)
    con.execute("CREATE INDEX rxrel_1 ON rxrel(cui1)")
    con.execute("CREATE INDEX rxrel_2 ON rxrel(cui2)")
    # terminology hierarchies (child -> parent) and MED-RT drug-disease relations
    con.execute("CREATE TABLE hier (child TEXT, parent TEXT, sab TEXT)")
    con.execute("CREATE TABLE medrt (cui1 TEXT, cui2 TEXT, rela TEXT)")
    n_hier = n_medrt = 0
    if (meta / "MRREL.RRF").exists():
        hrows, mrows = [], []
        with open(meta / "MRREL.RRF", encoding="utf-8") as fh:
            for line in fh:
                p = line.split("|")
                if p[14] != "N" or p[0] == p[4]:
                    continue
                # MRREL: REL is the relationship of the second concept to the first; PAR = CUI2 is a parent of CUI1
                if p[3] == "PAR" and p[10] in HIER_SABS:
                    hrows.append((p[0], p[4], p[10]))
                elif p[10] == "MED-RT" and p[7] in MEDRT_RELAS:
                    mrows.append((p[0], p[4], p[7]))
                if len(hrows) >= 100000:
                    con.executemany("INSERT INTO hier VALUES (?,?,?)", hrows); n_hier += len(hrows); hrows = []
        con.executemany("INSERT INTO hier VALUES (?,?,?)", hrows); n_hier += len(hrows)
        con.executemany("INSERT INTO medrt VALUES (?,?,?)", mrows); n_medrt = len(mrows)
    con.execute("CREATE INDEX hier_child ON hier(child)")
    con.execute("CREATE INDEX medrt_1 ON medrt(cui1)")
    con.execute("CREATE INDEX medrt_2 ON medrt(cui2)")
    con.execute("CREATE INDEX str_cui ON str(cui)")
    con.commit()
    report = {"strings": n, "concepts": len(pref), "fts5": fts, "sources": sorted(srcs), "db": str(db_path),
              "definitions": n_def, "rxnorm_relations": n_rel, "rxnorm_concepts": len(rxtty),
              "hierarchy_links": n_hier, "medrt_relations": n_medrt,
              "mrdef": (meta / "MRDEF.RRF").exists(), "mrrel": (meta / "MRREL.RRF").exists()}
    con.execute("CREATE TABLE meta (k TEXT, v TEXT)")
    con.execute("INSERT INTO meta VALUES ('report', ?)", (json.dumps(report),))
    con.commit()
    con.close()
    return report


class UMLSIndex:
    def __init__(self, db_path: str | Path):
        if not Path(db_path).exists():
            raise SystemExit(f"UMLS index {db_path} not found; run `mine4ms ontology-index-umls` first, "
                             "or set ontology.umls.db: null to map without UMLS")
        self.con = sqlite3.connect(str(db_path))
        self.fts = bool(self.con.execute(
            "SELECT count(*) FROM sqlite_master WHERE name='str_fts'").fetchone()[0])

    def _has(self, table: str) -> bool:
        return bool(self.con.execute("SELECT count(*) FROM sqlite_master WHERE name=?", (table,)).fetchone()[0])

    def definition(self, cui: str) -> tuple[str, str] | None:
        if not self._has("def"):
            return None
        rows = self.con.execute("SELECT sab, def FROM def WHERE cui=?", (cui,)).fetchall()
        if not rows:
            return None
        rows.sort(key=lambda r: DEF_PRIORITY.index(r[0]) if r[0] in DEF_PRIORITY else 99)
        return rows[0][1], rows[0][0]

    def rx_tty(self, cui: str) -> set[str]:
        if not self._has("rxtty"):
            return set()
        return {r[0] for r in self.con.execute("SELECT tty FROM rxtty WHERE cui=?", (cui,))}

    def ingredient(self, cui: str, max_depth: int = 3) -> tuple[str, str]:
        """RxNorm normalization: (ingredient CUI, how). A product, brand or form maps to its single
        ingredient (IN) or multi-ingredient (MIN); anything else is returned unchanged."""
        tty = self.rx_tty(cui)
        if not tty or tty & {"IN", "MIN"} or not self._has("rxrel"):
            return cui, "unchanged"
        frontier, seen = {cui}, {cui}
        for depth in range(1, max_depth + 1):
            nxt = set()
            for c in frontier:
                for (o,) in self.con.execute("SELECT cui2 FROM rxrel WHERE cui1=? UNION SELECT cui1 FROM rxrel "
                                             "WHERE cui2=?", (c, c)):
                    if o not in seen:
                        seen.add(o)
                        nxt.add(o)
            mins = sorted(c for c in nxt if "MIN" in self.rx_tty(c))
            ins = sorted(c for c in nxt if "IN" in self.rx_tty(c))
            if mins:
                return mins[0], f"MIN at depth {depth}"
            if len(ins) == 1:
                return ins[0], f"IN at depth {depth}"
            if len(ins) > 1:
                return cui, f"{len(ins)} ingredients, no MIN"
            frontier = {c for c in nxt if not (self.rx_tty(c) & {"IN", "MIN"})}
        return cui, "no ingredient found"

    def strings(self, cui: str, limit: int = 300) -> list[tuple[str, str]]:
        return [(r[0], r[1]) for r in self.con.execute("SELECT str, sab FROM str WHERE cui=? LIMIT ?", (cui, limit))]

    def best_label(self, cui: str) -> str:
        """A readable label: SNOMED CT, MeSH, RxNorm or ATC string; never a LOINC answer or a long
        product string; prefer uninverted, shorter strings."""
        cands = [(s, sab) for s, sab in self.strings(cui) if sab in LABEL_SAB_ORDER]
        if not cands:
            c = self.concept(cui)
            return c["pref"] if c else ""

        def key(x):
            s, sab = x
            return (len(s) > 60, ", " in s, s.isupper(), LABEL_SAB_ORDER.index(sab), len(s))
        return sorted(cands, key=key)[0][0]

    def rx_neighbors(self, cui: str) -> set[str]:
        if not self._has("rxrel"):
            return set()
        return {r[0] for r in self.con.execute("SELECT cui2 FROM rxrel WHERE cui1=? UNION SELECT cui1 FROM rxrel "
                                               "WHERE cui2=?", (cui, cui))}

    def lexical_support(self, query: str, cui: str) -> float:
        """Best similarity between the query and any string of the concept (or, for RxNorm, of its
        brands/forms one link away), on canonical forms."""
        from difflib import SequenceMatcher
        from .normalize import canonical
        q = canonical(query)
        qt = set(q.split())
        best = 0.0
        cuis = [cui] + sorted(self.rx_neighbors(cui))[:30]
        for c in cuis:
            for s, _ in self.strings(c, 120):
                k = canonical(s)
                if k == q:
                    return 1.0
                st = set(k.split())
                contain = 0.85 if qt and (qt <= st or st <= qt) else 0.0
                best = max(best, contain, SequenceMatcher(None, q, k).ratio())
        return round(best, 3)

    def ancestors(self, cui: str, max_depth: int = 4, sabs: tuple = ("ATC", "SNOMEDCT_US", "MSH")) -> list[tuple]:
        """(ancestor CUI, depth, source) breadth-first, nearest first."""
        if not self._has("hier"):
            return []
        out, seen, frontier = [], {cui}, [cui]
        for d in range(1, max_depth + 1):
            nxt = []
            for c in frontier:
                for p, sab in self.con.execute("SELECT parent, sab FROM hier WHERE child=?", (c,)):
                    if sab in sabs and p not in seen:
                        seen.add(p)
                        nxt.append(p)
                        out.append((p, d, sab))
            frontier = nxt
            if not frontier:
                break
        return out

    def medrt_for(self, cui: str) -> list[tuple[str, str]]:
        if not self._has("medrt"):
            return []
        return [(r[0], r[1]) for r in self.con.execute(
            "SELECT cui2, rela FROM medrt WHERE cui1=? UNION SELECT cui1, rela FROM medrt WHERE cui2=?", (cui, cui))]

    def medrt(self, a: str, b: str) -> set[str]:
        if not self._has("medrt"):
            return set()
        return {r[0] for r in self.con.execute("SELECT rela FROM medrt WHERE (cui1=? AND cui2=?) OR (cui1=? AND cui2=?)",
                                               (a, b, b, a))}

    def concept(self, cui: str) -> dict | None:
        r = self.con.execute("SELECT cui, pref, tuis, codes FROM concept WHERE cui=?", (cui,)).fetchone()
        if not r:
            return None
        return {"cui": r[0], "pref": r[1], "tuis": r[2].split(",") if r[2] else [], "codes": json.loads(r[3])}

    def search(self, query: str, allowed_tuis: set[str] | None, k: int) -> list[dict]:
        q = norm(query)
        hits: dict[str, float] = {}
        for (cui,) in self.con.execute("SELECT DISTINCT cui FROM str WHERE norm=?", (q,)):
            hits[cui] = 1.0
        toks = [t for t in q.split() if t not in STOP and len(t) > 1]
        if toks and len(hits) < k:
            if self.fts:
                expr = " OR ".join('"' + t.replace('"', "") + '"' for t in toks)
                rows = self.con.execute("SELECT cui, bm25(str_fts) FROM str_fts WHERE str_fts MATCH ? "
                                        "ORDER BY bm25(str_fts) LIMIT ?", (expr, k * 20)).fetchall()
                for cui, score in rows:
                    hits.setdefault(cui, 0.5 / (1.0 + max(0.0, score + 20) / 20))
            else:
                like = "%" + "%".join(toks) + "%"
                for (cui,) in self.con.execute("SELECT DISTINCT cui FROM str WHERE norm LIKE ? LIMIT ?",
                                               (like, k * 20)):
                    hits.setdefault(cui, 0.3)
        out = []
        for cui, score in sorted(hits.items(), key=lambda kv: -kv[1]):
            c = self.concept(cui)
            if not c or (allowed_tuis and not (set(c["tuis"]) & allowed_tuis)):
                continue
            out.append({**c, "score": round(score, 4), "lexical": self.lexical_support(query, cui)})
            if len(out) >= k:
                break
        return out
