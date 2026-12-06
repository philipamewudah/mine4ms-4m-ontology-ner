"""Figure 3, middle column: taxonomy induction with a bounded critic loop, and the structural checker.

1. Pre-pass: is-a links are kept only between concepts of the same backbone type; a seed link
   that crosses types is dropped (recorded) and the concept is placed again.
2. Terminology first: a grounded concept's UMLS ancestors (ATC for drugs, SNOMED CT and MeSH for
   the rest) are walked nearest first; an ancestor already in the ontology with the same type is
   proposed as the parent; an ancestor shared by several unplaced concepts becomes a proposed
   grouping class (e.g. an ATC drug class), labelled from the terminology.
3. Concept representations (default SapBERT, trained on UMLS synonyms; the loop's Stage A encoder
   is an option) and the whole agglomerative clustering tree: every maximal cohesive subtree of
   unplaced concepts is offered to the proposer as a possible grouping class.
4. Proposer agent: for every concept still unplaced, a parent from its own candidates
   (terminology ancestors in the ontology, embedding neighbours, class-like concepts of its type,
   or the type itself).
5. Critic agent: checks EVERY placement, including "directly under the type" (is there a better
   listed parent?) and every new grouping class; rejected placements return to the proposer with
   the critic's reasons, at most `taxonomy.critic_rounds` times; still rejected -> directly under
   the type and to expert review.
6. Structural checker: cycles, dangling parents, type mismatches, untyped concepts, concepts
   without a 4M domain, duplicate labels, shared synonyms, hubs, depth.
"""
from __future__ import annotations

import json
import logging
import random
from collections import Counter, defaultdict

import numpy as np

from .backbone import TYPES, top_type
from .normalize import canonical

log = logging.getLogger(__name__)
TYPE_PREFIX = "TYPE:"


def type_node(t: str) -> str:
    return TYPE_PREFIX + t


# ------------------------------------------------------------------------------------ embeddings
class EncoderEmbedder:
    """Sentence vectors from a Hugging Face encoder: CLS pooling (SapBERT) or mean pooling."""

    def __init__(self, model_path: str, pooling: str = "mean", max_length: int = 32, batch_size: int = 64):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.dev).eval()
        self.max_length, self.bs, self.pooling = max_length, batch_size, pooling
        self.name = f"{model_path} ({pooling} pooling)"

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.bs):
                b = self.tok(texts[i:i + self.bs], padding=True, truncation=True, max_length=self.max_length,
                             return_tensors="pt").to(self.dev)
                h = self.model(**b).last_hidden_state
                if self.pooling == "cls":
                    v = h[:, 0]
                else:
                    m = b["attention_mask"].unsqueeze(-1).float()
                    v = (h * m).sum(1) / m.sum(1).clamp(min=1)
                out.append(self.torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, 1))


def concept_text(c: dict) -> str:
    return c["label"]


# ------------------------------------------------------------------------------------ agents
PROPOSER_SYSTEM = (
    "You build the is-a hierarchy of a 4M ontology for nursing-home care. Every concept already has a type; "
    "a parent must be a more general concept of the SAME type (the child is a kind of the parent), not a "
    "related, associated, causing or treating concept, and not a 4M domain. Each concept comes with its own "
    "candidate parents. Choose the most specific candidate that is truly more general than the concept; choose "
    "the type itself (id starting with TYPE:) only if no candidate fits. Take earlier critic feedback into "
    "account. Answer JSON only: {\"placements\": [{\"concept_id\": id, \"parent_id\": candidate id}]}.")
GROUP_SYSTEM = (
    "You build the is-a hierarchy of a 4M ontology for nursing-home care. The concepts below are similar and "
    "share a type. Is there a more general concept of the same type that ALL of them are kinds of, and that "
    "is a recognised clinical category (e.g. 'Benzodiazepines', 'Assistive walking devices', 'Delirium "
    "symptoms')? If yes, give its short noun label, the members that are kinds of it, and its parent from the "
    "candidates (or the type). If not, answer null. Answer JSON only: {\"group\": null or {\"label\": text, "
    "\"members\": [ids], \"parent_id\": candidate id}}.")
CRITIC_SYSTEM = (
    "You are a critic checking is-a links in a clinical ontology for nursing-home care. For each link, is it "
    "true that EVERY instance of the child is a kind of the parent? Reject part-of, associated-with, "
    "caused-by, treated-by, belongs-to-domain and other non-is-a links. When the parent is the type itself, "
    "reject if one of the listed alternatives would be a correct, more specific parent, and name it. Also "
    "reject a correct parent that is too general when a listed alternative fits better. For new grouping "
    "classes, also judge whether the label is a real clinical category that all members belong to. Answer "
    "JSON only: {\"verdicts\": [{\"id\": id, \"ok\": true or false, \"reason\": short, "
    "\"suggested_parent_id\": id from the alternatives or null}]}.")


def _ok(v) -> bool:
    return v is True or str(v).strip().lower() in ("true", "yes", "1")


def _clusters_tree(ids: list[str], emb: np.ndarray, distance: float, max_size: int) -> list[list[str]]:
    """Maximal subtrees of the average-linkage tree whose merge distance is <= distance, split
    recursively until no subtree is larger than max_size; singletons are dropped."""
    if len(ids) < 2:
        return []
    from scipy.cluster.hierarchy import linkage, to_tree
    tree = to_tree(linkage(emb, method="average", metric="cosine"))
    out = []

    def leaves(n):
        return [ids[i] for i in n.pre_order()]

    def walk(n):
        if n.is_leaf():
            return
        if n.dist <= distance and n.get_count() <= max_size:
            out.append(leaves(n))
            return
        walk(n.get_left())
        walk(n.get_right())
    walk(tree)
    return [g for g in out if len(g) >= 2]


def _creates_cycle(concepts: dict, child: str, parent: str) -> bool:
    """True if parent is the child itself or one of its descendants."""
    seen, cur = set(), parent
    while cur in concepts and cur not in seen:
        if cur == child:
            return True
        seen.add(cur)
        cur = concepts[cur]["parent"]
    return False


def plabel_of(par, concepts):
    if par.startswith(TYPE_PREFIX):
        return TYPES.get(par[len(TYPE_PREFIX):], (par,))[0] + " (the type itself: nothing more specific)"
    return concepts[par]["label"] if par in concepts else par


def _new_id(concepts) -> str:
    n = 1 + max([int(k.split(":")[1]) for k in concepts if k.startswith("M4M:") and k[4:].isdigit()] or [0])
    return f"M4M:{n:06d}"


def induce_taxonomy(concepts: dict, embedder, llm, cfg_tax, version: str, umls=None) -> dict:
    """Places pending concepts; returns a report with every proposal, verdict and flag."""
    report = {"dropped_cross_type_links": [], "proposals": [], "new_groups": [], "critic_unresolved": [],
              "clusters": 0, "llm_calls": 0, "terminology_parents": 0, "terminology_groups": 0,
              "cluster_groups_proposed": 0}
    # 1. pre-pass
    for c in concepts.values():
        p = c["parent"]
        if p and not p.startswith(TYPE_PREFIX):
            pc = concepts.get(p)
            if pc is None or not c["type"] or not pc["type"] or pc["type"] != c["type"]:
                report["dropped_cross_type_links"].append({"concept_id": c["concept_id"], "parent": p,
                                                           "child_type": c["type"],
                                                           "parent_type": pc["type"] if pc else "missing"})
                c["parent"], c["placement"] = "", "pending"
        if not c["parent"]:
            if c["status"] == "seed" and c["placement"] == "seed" and not cfg_tax.place_seed_top_level:
                c["parent"] = type_node(c["type"]) if c["type"] else ""
            else:
                c["placement"] = "pending"
        elif c["placement"] == "type_root" and c["status"] != "seed" and cfg_tax.retry_type_root:
            c["placement"] = "pending"
    pending = sorted(k for k, c in concepts.items() if c["placement"] == "pending" and c["type"])
    if not pending:
        return report
    prop: dict[str, str] = {}            # concept -> proposed parent (concept id, TYPE:x or G:<key>)
    source: dict[str, str] = {}
    groups: dict[str, dict] = {}         # G:<key> -> {label, parent, cui, source, members}

    # 2. terminology
    by_cui = {c["umls_cui"]: k for k, c in concepts.items() if c.get("umls_cui")}
    term_anc: dict[str, list] = {}
    if umls is not None and cfg_tax.use_terminology:
        sabs = tuple(cfg_tax.terminology_sabs)
        shared = defaultdict(list)
        for k in pending:
            c = concepts[k]
            if not c.get("umls_cui"):
                continue
            anc = umls.ancestors(c["umls_cui"], cfg_tax.terminology_depth,
                                 ("ATC",) + sabs if top_type(c["type"]) == "Drug" else sabs)
            term_anc[k] = anc
            hit = next((by_cui[a] for a, _, _ in anc if a in by_cui and by_cui[a] != k
                        and concepts[by_cui[a]]["type"] == c["type"] and not _creates_cycle(concepts, k, by_cui[a])),
                       None)
            if hit:
                prop[k], source[k] = hit, "terminology"
                report["terminology_parents"] += 1
            else:
                for a, d, sab in anc[: cfg_tax.terminology_group_ancestors]:
                    shared[(c["type"], a)].append((k, d))
        used = set()
        for (ctype, a), mem in sorted(shared.items(), key=lambda kv: (-len(kv[1]), kv[0][1])):
            mem = [m for m, _ in mem if m not in prop and m not in used]
            if len(mem) < 2:
                continue
            label = umls.best_label(a)
            if not label:
                continue
            key = f"G:T{a}"
            gpar = next((by_cui[x] for x, _, _ in umls.ancestors(a, cfg_tax.terminology_depth)
                         if x in by_cui and concepts[by_cui[x]]["type"] == ctype), type_node(ctype))
            groups[key] = {"label": label, "parent": gpar, "cui": a, "source": "terminology",
                           "type": ctype, "members": mem}
            for m in mem:
                prop[m], source[m] = key, "terminology group"
                used.add(m)
            report["terminology_groups"] += 1

    # 3. representations and the clustering tree
    ids = sorted(concepts)
    pos = {k: i for i, k in enumerate(ids)}
    emb = embedder([concept_text(concepts[k]) for k in ids])
    class_like = Counter(c["parent"] for c in concepts.values())
    by_type = defaultdict(list)
    for k in pending:
        by_type[concepts[k]["type"]].append(k)

    def candidates(k: str) -> list[str]:
        c = concepts[k]
        out = [type_node(c["type"])]
        for a, _, _ in term_anc.get(k, []):
            x = by_cui.get(a)
            if x and x != k and concepts[x]["type"] == c["type"] and x not in out:
                out.append(x)
        placed = [pos[x] for x, cc in concepts.items() if cc["type"] == c["type"] and x != k
                  and cc["placement"] != "pending"]
        if placed:
            sims = emb[placed] @ emb[pos[k]]
            for j in np.argsort(-sims)[: cfg_tax.candidate_parents]:
                x = ids[placed[j]]
                if x not in out:
                    out.append(x)
        for x, cc in concepts.items():
            if cc["type"] == c["type"] and x != k and (class_like[x] > 0 or cc["status"] == "group") and x not in out:
                out.append(x)
        return [x for x in out if not _creates_cycle(concepts, k, x)][: cfg_tax.max_candidates]

    for ctype, members in sorted(by_type.items()):
        free = [k for k in members if k not in prop]
        for cl in _clusters_tree(free, emb[[pos[k] for k in free]], cfg_tax.group_distance, cfg_tax.max_cluster_size):
            report["clusters"] += 1
            cands = sorted({x for k in cl for x in candidates(k)} - set(cl))
            q = {"type": TYPES[ctype][0], "concepts": [{"id": k, "label": concepts[k]["label"]} for k in cl],
                 "candidate_parents": [{"id": x, "label": plabel_of(x, concepts)} for x in cands]}
            out = llm.json(GROUP_SYSTEM, json.dumps(q, ensure_ascii=False))
            report["llm_calls"] += 1
            g = out.get("group") if isinstance(out, dict) else None
            if not isinstance(g, dict) or not str(g.get("label", "")).strip():
                continue
            mem = [m for m in (g.get("members") or cl) if m in cl and m not in prop]
            if len(mem) < 2:
                continue
            key = f"G:C{report['clusters']}"
            par = g.get("parent_id") if g.get("parent_id") in cands else type_node(ctype)
            groups[key] = {"label": str(g["label"]).strip()[:80], "parent": par, "cui": "", "source": "cluster",
                           "type": ctype, "members": mem}
            for m in mem:
                prop[m], source[m] = key, "cluster group"
            report["cluster_groups_proposed"] += 1

    # 4. proposer for the rest
    def propose(keys: list[str], feedback: list[dict]):
        for i in range(0, len(keys), cfg_tax.critic_batch):
            batch = keys[i:i + cfg_tax.critic_batch]
            q = {"concepts": [{"concept_id": k, "label": concepts[k]["label"], "type": TYPES[concepts[k]["type"]][0],
                               "synonyms": sorted(concepts[k]["exact"])[:4],
                               "candidate_parents": [{"id": x, "label": plabel_of(x, concepts)} for x in candidates(k)]}
                              for k in batch],
                 "critic_feedback": [f for f in feedback if f["id"] in batch]}
            out = llm.json(PROPOSER_SYSTEM, json.dumps(q, ensure_ascii=False))
            report["llm_calls"] += 1
            got = {pl.get("concept_id"): pl.get("parent_id") for pl in out.get("placements") or []}
            for k in batch:
                par = got.get(k)
                prop[k] = par if par in candidates(k) else type_node(concepts[k]["type"])
                source[k] = "proposer"
    propose([k for k in pending if k not in prop], [])

    # 5. critic loop over every placement and every group
    group_of = {m: key for key, g in groups.items() for m in g["members"]}
    todo = list(pending) + list(groups)
    final: dict[str, str] = {}
    for rnd in range(cfg_tax.critic_rounds + 1):
        rejected, feedback = [], []
        for i in range(0, len(todo), cfg_tax.critic_batch):
            batch = todo[i:i + cfg_tax.critic_batch]
            links = []
            for x in batch:
                if x in groups:
                    g = groups[x]
                    links.append({"id": x, "child": f"{g['label']} (new grouping class for: "
                                  + ", ".join(concepts[m]["label"] for m in g["members"][:8]) + ")",
                                  "parent": plabel_of(g["parent"], concepts)})
                else:
                    par = prop[x]
                    plab = groups[par]["label"] + " (new grouping class)" if par in groups else plabel_of(par, concepts)
                    links.append({"id": x, "child": concepts[x]["label"], "parent": plab,
                                  "alternatives": [{"id": a, "label": plabel_of(a, concepts)} for a in candidates(x)
                                                   if a != par][:12]})
            cv = llm.json(CRITIC_SYSTEM, json.dumps({"links": links}, ensure_ascii=False))
            report["llm_calls"] += 1
            verd = {v.get("id"): v for v in cv.get("verdicts") or []}
            for x in batch:
                v = verd.get(x, {"ok": False, "reason": "no verdict"})
                ok = _ok(v.get("ok"))
                report["proposals"].append({"round": rnd, "id": x, "parent": groups[x]["parent"] if x in groups
                                            else prop[x], "source": "group" if x in groups else source.get(x, ""),
                                            "critic_ok": ok, "reason": str(v.get("reason", ""))[:200]})
                if ok:
                    final[x] = groups[x]["parent"] if x in groups else prop[x]
                else:
                    rejected.append(x)
                    feedback.append({"id": x, "rejected_parent": plabel_of(prop.get(x, ""), concepts) if x not in groups
                                     else groups[x]["label"], "reason": v.get("reason", ""),
                                     "suggested_parent_id": v.get("suggested_parent_id")})
        if not rejected:
            break
        if rnd == cfg_tax.critic_rounds:
            for x in rejected:
                if x not in groups:
                    final[x] = type_node(concepts[x]["type"])
                    report["critic_unresolved"].append(x)
            break
        # rejected groups dissolve; their members go back to the proposer
        for x in [r for r in rejected if r in groups]:
            for m in groups[x]["members"]:
                if m not in rejected:
                    rejected.append(m)
                final.pop(m, None)
            groups.pop(x)
        rej_concepts = [x for x in rejected if x in concepts]
        for f in feedback:
            sp = f.get("suggested_parent_id")
            if f["id"] in concepts and sp in candidates(f["id"]):
                prop[f["id"]], source[f["id"]] = sp, "critic suggestion"
        propose([x for x in rej_concepts if not any(f["id"] == x and f.get("suggested_parent_id") in candidates(x)
                                                    for f in feedback)], feedback)
        todo = rej_concepts

    # create accepted groups, then apply placements
    gid = {}
    for key, g in groups.items():
        if key not in final:
            continue
        exist = next((x for x, c in concepts.items() if c["type"] == g["type"] and
                      (canonical(c["label"]) == canonical(g["label"]) or (g["cui"] and c.get("umls_cui") == g["cui"]))),
                     None)
        if exist:
            gid[key] = exist
            continue
        cid = _new_id(concepts)
        dom = set().union(*(concepts[m]["domains"] for m in g["members"]))
        concepts[cid] = {"concept_id": cid, "label": g["label"], "type": g["type"], "domains": dom,
                         "parent": final[key], "placement": "type_root" if final[key].startswith(TYPE_PREFIX)
                         else "placed", "status": "group", "umls_cui": g["cui"], "codes": {}, "exact": set(),
                         "hidden": set(), "related": set(), "definition": "", "definition_source": "",
                         "source_iri": "", "version_added": version, "evidence_spans": 0,
                         "provenance": f"{version}: grouping class from {g['source']}, accepted by critic"}
        gid[key] = cid
        report["new_groups"].append({"concept_id": cid, "label": g["label"], "source": g["source"],
                                     "cui": g["cui"], "members": g["members"]})
    for k in pending:
        par = final.get(k, type_node(concepts[k]["type"]))
        if par in groups or par.startswith("G:"):
            par = gid.get(par, type_node(concepts[k]["type"]))
        if _creates_cycle(concepts, k, par):
            par = type_node(concepts[k]["type"])
        concepts[k]["parent"] = par
        concepts[k]["placement"] = "type_root" if par.startswith(TYPE_PREFIX) else "placed"
        concepts[k]["provenance"] += f"; {version}: placed ({source.get(k, 'proposer')}, critic-checked)"
    return report


# ------------------------------------------------------------------------------------ structure
def check_structure(concepts: dict, cfg_tax) -> dict:
    errors, warnings = [], []

    def err(kind, cid, detail=""):
        errors.append({"check": kind, "concept_id": cid, "detail": detail})

    def warn(kind, cid, detail=""):
        warnings.append({"check": kind, "concept_id": cid, "detail": detail})

    children = Counter()
    for k, c in concepts.items():
        if not c["type"] or c["type"] not in TYPES:
            err("untyped", k, c["type"])
        if not c["domains"]:
            err("no_4m_domain", k)
        p = c["parent"]
        if not p:
            err("no_parent", k)
        elif p.startswith(TYPE_PREFIX):
            if c["type"] and p[len(TYPE_PREFIX):] != c["type"]:
                err("type_mismatch", k, f"{c['type']} under {p}")
        elif p not in concepts:
            err("dangling_parent", k, p)
        else:
            children[p] += 1
            if concepts[p]["type"] != c["type"]:
                err("type_mismatch", k, f"{c['type']} under {concepts[p]['type']} ({p})")
    # cycles and depth
    depth = {}
    for k in concepts:
        seen, cur, d = [], k, 0
        while cur in concepts and concepts[cur]["parent"] and not concepts[cur]["parent"].startswith(TYPE_PREFIX):
            if cur in seen:
                err("cycle", k, " -> ".join(seen))
                break
            seen.append(cur)
            cur = concepts[cur]["parent"]
            d += 1
        depth[k] = d
        if d > cfg_tax.max_depth:
            warn("deep", k, str(d))
    for p, n in children.items():
        if n > cfg_tax.hub_max_children:
            warn("hub", p, f"{n} children")
    type_root = Counter(c["parent"] for c in concepts.values() if c["parent"].startswith(TYPE_PREFIX))
    for t, n in type_root.items():
        if n > cfg_tax.hub_max_children:
            warn("hub", t, f"{n} concepts directly under the type")
    labels = defaultdict(list)
    syns = defaultdict(set)
    for k, c in concepts.items():
        labels[(canonical(c["label"]), top_type(c["type"]) if c["type"] else "")].append(k)
        for s in c["exact"]:
            syns[canonical(s)].add(k)
    for (lab, _), ks in labels.items():
        if len(ks) > 1:
            for k in ks:
                err("duplicate_label", k, f"{lab}: {ks}")
    for s, ks in syns.items():
        if len(ks) > 1:
            for k in sorted(ks):
                warn("shared_exact_synonym", k, f"{s}: {sorted(ks)}")
    return {"errors": errors, "warnings": warnings,
            "counts": {"errors": dict(Counter(e["check"] for e in errors)),
                       "warnings": dict(Counter(w["check"] for w in warnings))},
            "depth": dict(Counter(depth.values())),
            "directly_under_type": sum(type_root.values()),
            "concepts": len(concepts)}


def sample_edges(concepts: dict, report: dict, rate: float, minimum: int, seed: int) -> list[str]:
    accepted = sorted({p["id"] for p in report["proposals"] if p["critic_ok"] and p["id"] in concepts
                       and p["id"] not in report["critic_unresolved"]})
    rng = random.Random(seed)
    return rng.sample(accepted, min(len(accepted), max(minimum, round(rate * len(accepted)))))
