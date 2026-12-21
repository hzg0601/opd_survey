#!/usr/bin/env python3
"""Deterministic Wave-1b dedup for the OPD survey pipeline.

Reads the three extract CSVs, normalizes arXiv IDs / titles, merges duplicates,
assigns stable master IDs, and writes CSV + XLSX master, a Markdown QA report,
and a JSON summary. Uses only the Python standard library.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("D:/codes/opd_survey")
EXTRACTS = BASE / "extracts"
DEDUP = BASE / "dedup"
INPUTS = {
    "A": EXTRACTS / "repo_A_entries.csv",
    "B": EXTRACTS / "repo_B_entries.csv",
    "C": EXTRACTS / "repo_C_entries.csv",
}

MASTER_FIELDS = [
    "master_id", "arxiv_id", "id_type", "title_en", "title_aliases", "authors",
    "year", "url", "primary_category", "all_role_labels", "repo_sections",
    "source_notes", "source_tags", "taxonomy_labels", "title_zh", "abstract_zh",
    "method_zh", "abstract_source", "method_source", "in_survey_focus",
    "priority_rank",
]

# Priority arXiv IDs explicitly called out by the pipeline owner.
PRIORITY_IDS = [
    "2306.08543", "2306.13649", "2402.03898", "2602.12125", "2601.18734",
    "2601.19897", "2601.20802", "2511.10643", "2505.09388", "2310.08461",
    "2401.01335", "2009.07253", "2209.15189", "1803.03835", "2402.12030",
    "2410.11325", "2503.02832", "2506.02208", "2407.14622", "2504.14945",
    "2504.19024", "2604.00626", "2605.18141", "2606.22793", "2608.25936",
    "2604.13010", "2604.07941",
]

# repo A: "Curator's Picks - where to start" reading order (README lines 1366ff).
A_PICK_URLS = [
    "thinkingmachines.ai/blog/on-policy-distillation/",
    "arxiv.org/abs/2505.09388",
    "tinker-cookbook",
    "arxiv.org/abs/2604.13016",
    "arxiv.org/abs/2601.18734",
    "arxiv.org/abs/2602.12125",
    "arxiv.org/abs/2604.00626",
    "huggingface/trl/tree/main/trl/experimental",
    "arxiv.org/abs/2511.10643",
    "arxiv.org/abs/2603.25562",
    "arxiv.org/abs/2605.16826",
    "arxiv.org/abs/2605.27028",
    "arxiv.org/abs/2606.09471",
    "arxiv.org/abs/2607.05184",
]

# repo C: resources/reading-order.md numbered paths + the "Start reading" table.
C_READING_IDS = [
    "2306.13649", "2306.08543", "2601.18734", "2601.20802", "2604.13016",
    "2609.34234", "2609.34225", "2402.03898", "2603.07079", "2604.12002",
    "2604.14084", "2604.10688", "2604.13010", "2605.03677", "2605.07725",
    "2604.16830", "2606.07082", "2606.13657", "2606.26091", "2505.09388",
    "2501.12948", "2408.00118",
]

ROLE_PRIORITY = {"survey": 0, "foundation": 1, "position": 2, "core": 3, "other": 4}
FOCUS_ROLES = {"survey", "foundation", "position"}
CONF_RANK = {"high": 3, "medium": 2, "low": 1}

# Generic terms are not distinctive method short names; exclude from collision QA.
GENERIC_ALIAS_TERMS = {
    "opd", "llm", "mllm", "rl", "kd", "kl", "sft", "grpo", "rlvr", "rlhf", "dpo",
    "ppo", "ema", "vlm", "llm", "ai", "qa", "gpu", "api", "js", "id", "pi", "sd",
    "mdp", "api", "ar", "asr", "ocr", "gui", "ood", "sota", "gpt", "qwen", "eagle",
}

NEW_ARXIV_RE = re.compile(r"\b(\d{4}\.\d{4,5})(v\d+)?\b")
OLD_ARXIV_RE = re.compile(r"\b([a-z][a-z-]*(?:\.[a-z]{2})?/\d{7})(v\d+)?\b", re.I)
STOP_TITLE_WORDS = {"a", "an", "the", "on", "in", "of", "for", "and", "with", "revisiting"}

# section-path keyword -> primary_category (evaluated in order).
CATEGORY_RULES = [
    (r"survey|position paper|essay|overview", "survey"),
    (r"foundation|background|seminal", "foundation"),
    (r"self-distill|privileged", "self_distillation"),
    (r"speculative", "speculative_decoding"),
    (r"black-box|black box|outcome-based|discriminator", "black_box_opd"),
    (r"white-box|external teacher|larger external", "external_teacher_opd"),
    (r"industrial|production|technical report", "industrial_report"),
    (r"framework|toolkit|implementation|codebase|training framework", "framework_toolkit"),
    (r"efficiency|systems|privacy", "efficiency_systems"),
    (r"multimodal|vision-language|vlm|video|audio|image|diffusion|flow|generative media", "multimodal_opd"),
    (r"agent|embodied|tool-use|multi-turn", "agent_embodied_opd"),
    (r"hybrid|reinforcement|\brl\b|preference|reward", "opd_rl_hybrid"),
    (r"teacher and supervision|supervision construction", "teacher_supervision"),
    (r"data and training", "data_training_dynamics"),
    (r"objective|update rule|stability|loss", "objectives_update_rules"),
    (r"mechanism|failure|evaluation|mismatch", "mechanisms_failure_eval"),
    (r"application|system", "applications_systems"),
    (r"adjacent|enabling|cross-tokenizer", "adjacent_enabling"),
]


def parse_json(raw: str):
    if not raw or not raw.strip():
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except (ValueError, TypeError):
        return {}


def norm_arxiv(row: dict) -> str:
    """Extract a normalized arXiv ID from ID field, URL, or extra_json."""
    extra = parse_json(row.get("extra_json", ""))
    candidates = [
        row.get("arxiv_id_raw", ""),
        row.get("url", ""),
        str(extra.get("paper_id", "")),
        str(extra.get("latest_version", "")),
    ]
    for text in candidates:
        if not text:
            continue
        m = NEW_ARXIV_RE.search(text)
        if m:
            return m.group(1).lower()
        m = OLD_ARXIV_RE.search(text)
        if m:
            return m.group(1).lower()
    return ""


def norm_title(title: str) -> str:
    if not title:
        return ""
    t = title.strip().lower()
    t = re.sub(r"^\s*arxiv\s*:\s*", "", t)
    t = re.sub(r"^(a|an|the)\s+", "", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def make_key(arxiv: str, title: str, url: str):
    """Return (key_type, key_string). arXiv IDs are the primary key."""
    if arxiv:
        return "arxiv", arxiv
    nt = norm_title(title)
    if nt and len(nt) >= 3:
        return "title", nt
    if url:
        if re.search(r"blog|substack|medium\.com|thinkingmachines\.ai", url, re.I):
            slug = re.sub(r"[^a-z0-9]+", "-", url.lower()).strip("-")[-60:]
            return "blog", "BLOG::" + slug
        return "url", "URL::" + hashlib.md5(url.encode("utf-8")).hexdigest()
    return "url", "URL::" + hashlib.md5((title or "unknown").encode("utf-8")).hexdigest()


def extract_aliases(raw_title: str, extra: dict, canonical: str) -> set:
    aliases = set()
    # Leading method acronym / short name of every observed title.
    if raw_title:
        m = re.match(r"\s*([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)", raw_title)
        if m:
            token = m.group(1)
            if len(token) >= 2 and token.lower() not in STOP_TITLE_WORDS:
                aliases.add(token)
    explicit = extra.get("aliases", [])
    if isinstance(explicit, str):
        explicit = [x for x in re.split(r"[;,]", explicit) if x.strip()]
    for item in explicit if isinstance(explicit, list) else []:
        if isinstance(item, str) and item.strip():
            aliases.add(item.strip())
    for detail in extra.get("technical_details", []) or []:
        if isinstance(detail, dict) and detail.get("Resource"):
            aliases.add(str(detail["Resource"]).strip())
    aliases.discard(canonical)
    return aliases


def canonical_short_name(rows: list) -> str:
    """Most frequent leading short name from repo A (else B) titles in a group."""
    counts = Counter()
    for repo in ("A", "B"):
        for r in rows:
            if r["repo"] != repo:
                continue
            m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9-]{1,14})", r.get("title_en_raw", "") or "")
            if m and m.group(1).lower() not in STOP_TITLE_WORDS:
                counts[m.group(1)] += 1
        if counts:
            break
    return counts.most_common(1)[0][0] if counts else ""


def pick_title(rows: list, short_name: str):
    """Longest title, preferring repos B/C, then titles retaining the short name."""
    def score(pair):
        idx, r = pair
        t = r.get("title_en_raw", "") or ""
        return (
            1 if r["repo"] in {"B", "C"} else 0,
            1 if short_name and short_name.lower() in t.lower() else 0,
            len(t.split()),
            len(t),
            -idx,
        )
    best = max(enumerate(rows), key=score)[1]
    return best.get("title_en_raw", "") or ""


def pick_authors(rows: list) -> str:
    for r in rows:
        if r["repo"] == "C" and r.get("authors", "").strip():
            return r["authors"].strip()
    candidates = [r.get("authors", "").strip() for r in rows if r.get("authors", "").strip()]
    return max(candidates, key=len) if candidates else ""


def pick_url(rows: list, arxiv: str) -> str:
    if arxiv:
        for r in rows:
            if arxiv in r.get("url", "").lower():
                return r["url"].strip()
    for r in rows:
        if r["repo"] in {"B", "C"} and r.get("url", "").strip():
            return r["url"].strip()
    for r in rows:
        if r.get("url", "").strip():
            return r["url"].strip()
    return ""


def pick_year(rows: list) -> str:
    vals = [r["year"].strip() for r in rows if r.get("year", "").strip()]
    if not vals:
        return ""
    counts = Counter(vals)
    return sorted(counts, key=lambda v: (-counts[v], -int(v) if v.isdigit() else 0, v))[0]


def choose_role(rows: list) -> str:
    labels = {r["role_label"].strip().lower() for r in rows if r.get("role_label", "").strip()}
    if not labels:
        return "other"
    return sorted(labels, key=lambda x: (ROLE_PRIORITY.get(x, 9), x))[0]


def choose_section(rows: list) -> str:
    """Section from the highest-priority role row, preferring B/C."""
    def rank(pair):
        idx, r = pair
        role = r.get("role_label", "").strip().lower()
        return (
            ROLE_PRIORITY.get(role, 9),
            0 if r["repo"] in {"B", "C"} else 1,
            idx,
        )
    return min(enumerate(rows), key=rank)[1].get("section_path", "") or ""


def derive_primary_category(section: str, role: str, tags: str) -> str:
    if role in FOCUS_ROLES:
        return role
    hay = (section + " " + tags).lower()
    for pattern, cat in CATEGORY_RULES:
        if re.search(pattern, hay):
            return cat
    return "other"


def source_notes(rows: list) -> str:
    notes = []
    for r in rows:
        val = r.get("one_line_note", "").strip()
        if val and val not in notes:
            notes.append(val)
        extra = parse_json(r.get("extra_json", ""))
        for key in ("notes", "role_reason", "objective"):
            v = extra.get(key)
            if isinstance(v, str) and v.strip() and v.strip() not in notes:
                notes.append(v.strip())
        for detail in extra.get("technical_details", []) or []:
            if isinstance(detail, dict) and detail.get("Notes"):
                v = str(detail["Notes"]).strip()
                if v and v not in notes:
                    notes.append(v)
    return " | ".join(notes)


def source_tags(rows: list) -> str:
    tags = set()
    for r in rows:
        for token in re.split(r"[;,]", r.get("tags", "") or ""):
            token = token.strip()
            if token:
                tags.add(token)
    return " | ".join(sorted(tags))


def taxonomy_labels(rows: list) -> str:
    labels = set()
    for r in rows:
        sec = r.get("section_path", "").strip()
        if sec:
            labels.add(sec)
            labels.update(p.strip() for p in sec.split(">") if p.strip())
        extra = parse_json(r.get("extra_json", ""))
        for key in ("taxonomy_labels",):
            v = extra.get(key)
            if isinstance(v, list):
                labels.update(str(x).strip() for x in v if str(x).strip())
        for key in ("topic_label", "subsection", "home_section"):
            v = extra.get(key)
            if isinstance(v, str) and v.strip():
                labels.add(v.strip())
    return " | ".join(sorted(labels))


def confidence_max(rows: list) -> str:
    vals = [r.get("confidence", "").strip() for r in rows if r.get("confidence", "").strip()]
    if not vals:
        return ""
    return max(vals, key=lambda v: (CONF_RANK.get(v.lower(), 0), v))


def build_priority_maps():
    """arxiv id / url fragment -> numeric rank (lower = higher priority)."""
    ranks = {}
    for i, url in enumerate(A_PICK_URLS):
        m = NEW_ARXIV_RE.search(url)
        if m:
            ranks.setdefault(("arxiv", m.group(1)), 1 + i)
        else:
            ranks.setdefault(("url", url.lower()), 1 + i)
    for i, aid in enumerate(C_READING_IDS):
        ranks.setdefault(("arxiv", aid), 100 + i)
    for i, aid in enumerate(PRIORITY_IDS):
        ranks.setdefault(("arxiv", aid), 200 + i)
    return ranks


PRIORITY_MAPS = build_priority_maps()


def priority_rank(arxiv: str, url: str, b_foundation_rank: int, explicit_ids: set) -> int:
    candidates = []
    if arxiv:
        key = ("arxiv", arxiv)
        if key in PRIORITY_MAPS:
            candidates.append(PRIORITY_MAPS[key])
    low_url = (url or "").lower()
    for (kind, value), rank in PRIORITY_MAPS.items():
        if kind == "url" and value in low_url:
            candidates.append(rank)
    if b_foundation_rank is not None:
        candidates.append(b_foundation_rank)
    if arxiv in explicit_ids:
        candidates.append(250)
    return min(candidates) if candidates else 10000


def merge_group(rows: list, key_type: str, key_value: str,
                b_foundation_ranks: dict) -> dict:
    arxiv = ""
    for r in rows:
        if norm_arxiv(r):
            arxiv = norm_arxiv(r)
            break
    title = pick_title(rows, canonical_short_name(rows))
    title_l = title.lower()
    aliases = set()
    for r in rows:
        aliases |= extract_aliases(r.get("title_en_raw", ""), parse_json(r.get("extra_json", "")), title_l)
    # Short canonical names themselves become aliases (e.g. MiniLLM, Qwen3).
    for r in rows:
        t = (r.get("title_en_raw", "") or "").strip()
        if t and t.lower() != title_l and len(t.split()) <= 3:
            aliases.add(t)
    role = choose_role(rows)
    section = choose_section(rows)
    url = pick_url(rows, arxiv)
    tags = source_tags(rows)
    labels = sorted({r["role_label"].strip().lower() for r in rows if r.get("role_label", "").strip()},
                    key=lambda x: (ROLE_PRIORITY.get(x, 9), x))
    repo_sections = sorted({f"{r['repo']}::{r.get('section_path','').strip()}" for r in rows})
    b_rank = None
    for r in rows:
        rid = id(r)
        if rid in b_foundation_ranks:
            b_rank = min(b_rank, b_foundation_ranks[rid]) if b_rank else b_foundation_ranks[rid]
    return {
        "master_id": 0,
        "arxiv_id": arxiv,
        "id_type": key_type,
        "title_en": title,
        "title_aliases": " | ".join(sorted(aliases)),
        "authors": pick_authors(rows),
        "year": pick_year(rows),
        "url": url,
        "primary_category": derive_primary_category(section, role, tags),
        "all_role_labels": " | ".join(labels),
        "repo_sections": " | ".join(repo_sections),
        "source_notes": source_notes(rows),
        "source_tags": tags,
        "taxonomy_labels": taxonomy_labels(rows),
        "title_zh": "",
        "abstract_zh": "",
        "method_zh": "",
        "abstract_source": "",
        "method_source": "",
        "in_survey_focus": "true" if (role in FOCUS_ROLES or arxiv in PRIORITY_IDS) else "false",
        "priority_rank": priority_rank(arxiv, url, b_rank, set(PRIORITY_IDS)),
        "_repos": sorted({r["repo"] for r in rows}),
        "_key": key_value,
        "_n_rows": len(rows),
    }


# ----------------------------- minimal XLSX writer -----------------------------
def _xml_escape(value: str) -> str:
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(value))
    return (value.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _col_letter(index: int) -> str:
    letters = ""
    while index:
        index, rem = divmod(index - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def write_xlsx(path: Path, headers: list, rows: list):
    numeric_cols = {"master_id", "year", "priority_rank"}
    sheet_rows = []
    for r_idx, row in enumerate([headers] + rows, start=1):
        cells = []
        for c_idx, header in enumerate(headers, start=1):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            value = row[c_idx - 1] if isinstance(row, (list, tuple)) else row[header]
            if r_idx > 1 and header in numeric_cols and str(value).strip().lstrip("-").isdigit():
                cells.append(f'<c r="{ref}"><v>{int(str(value).strip())}</v></c>')
            else:
                text = _xml_escape(value if value is not None else "")
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{text}</t></is></c>')
        sheet_rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')

    sheet = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
             '<sheetData>' + "".join(sheet_rows) + '</sheetData></worksheet>')
    content_types = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '</Types>')
    root_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>')
    workbook = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="dedup_master" sheetId="1" r:id="rId1"/></sheets></workbook>')
    workbook_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>')
    styles = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="1"><fill><patternFill patternType="none"/></fill></fills>'
        '<borders count="1"><border/></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
        '</styleSheet>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("xl/workbook.xml", workbook)
        z.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        z.writestr("xl/worksheets/sheet1.xml", sheet)
        z.writestr("xl/styles.xml", styles)


def write_csv(path: Path, rows: list):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MASTER_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    DEDUP.mkdir(parents=True, exist_ok=True)
    all_rows = []
    input_counts = {}
    for repo, path in INPUTS.items():
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        input_counts[repo] = len(rows)
        for r in rows:
            r["repo"] = repo
            all_rows.append(r)

    groups = defaultdict(list)
    for r in all_rows:
        arxiv = norm_arxiv(r)
        key_type, key_value = make_key(arxiv, r.get("title_en_raw", ""), r.get("url", ""))
        groups[(key_type, key_value)].append(r)

    # repo B "Foundations" reading order: source_line order.
    b_foundation_rows = [r for r in all_rows if r["repo"] == "B"
                         and ("foundation" in r.get("section_path", "").lower()
                              or r.get("role_label", "").lower() in FOCUS_ROLES)]
    def b_order(r):
        extra = parse_json(r.get("extra_json", ""))
        line = extra.get("source_line", 10**9)
        return (line if isinstance(line, int) else 10**9, id(r))
    b_foundation_ranks = {id(r): 300 + i for i, r in enumerate(sorted(b_foundation_rows, key=b_order))}

    masters = [merge_group(rows, key_type, key_value, b_foundation_ranks)
               for (key_type, key_value), rows in groups.items()]
    # Stable master_id: arXiv keys first, then title/url/blog keys; sort within by key.
    masters.sort(key=lambda m: (0 if m["id_type"] == "arxiv" else 1, m["_key"]))
    for i, m in enumerate(masters, start=1):
        m["master_id"] = i

    write_csv(DEDUP / "dedup_master.csv", masters)
    write_xlsx(DEDUP / "dedup_master.xlsx", MASTER_FIELDS,
               [[m[f] for f in MASTER_FIELDS] for m in masters])

    # ------------------------------- QA checks -------------------------------
    anchors = {
        "2306.08543": "MiniLLM",
        "2306.13649": "GKD",
        "2402.03898": "DistiLLM",
        "2602.12125": "ExOPD",
        "2601.18734": "OPSD",
        "2601.19897": "SDFT",
        "2505.09388": "Qwen3",
    }
    anchor_results = []
    for aid, expected in anchors.items():
        matches = [m for m in masters if m["arxiv_id"] == aid]
        ok = len(matches) == 1 and expected.lower() in matches[0]["title_en"].lower()
        anchor_results.append({
            "arxiv_id": aid, "expected": expected, "rows": len(matches),
            "title": matches[0]["title_en"] if matches else "", "pass": bool(ok),
        })

    by_arxiv = defaultdict(list)
    for m in masters:
        if m["arxiv_id"]:
            by_arxiv[m["arxiv_id"]].append(m)
    collisions = []
    for aid, ms in by_arxiv.items():
        if len(ms) > 1:
            collisions.append((aid, [m["master_id"] for m in ms]))
    # Short-name collision check: distinctive method names shared by different arXiv IDs.
    alias_to_arxiv = defaultdict(set)
    for m in masters:
        if not m["arxiv_id"]:
            continue
        for alias in [m["title_en"]] + [a for a in m["title_aliases"].split(" | ") if a]:
            token = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9-]{1,14})", alias)
            if not token:
                continue
            name = token.group(1)
            if (3 <= len(name) <= 14 and name.lower() not in GENERIC_ALIAS_TERMS
                    and re.search(r"[A-Z]{2}|[A-Z]-[A-Z]|[a-z][A-Z]", name)):
                alias_to_arxiv[name.lower()].add(m["arxiv_id"])
    short_name_collisions = {a: sorted(v) for a, v in alias_to_arxiv.items() if len(v) > 1}

    multi = [m for m in masters if len(m["_repos"]) >= 2]
    overlap_counter = Counter("+".join(m["_repos"]) for m in multi)

    cat_counts = Counter(m["primary_category"] for m in masters)
    role_counts = Counter(m["all_role_labels"].split(" | ")[0] for m in masters)
    focus_count = sum(1 for m in masters if m["in_survey_focus"] == "true")
    with_arxiv = sum(1 for m in masters if m["arxiv_id"])
    total_in = sum(input_counts.values())

    report = []
    report.append("# Dedup Wave 1b Report\n")
    report.append("## Input counts\n")
    for repo, n in input_counts.items():
        report.append(f"- repo {repo}: {n} rows")
    report.append(f"- Total input rows: {total_in}\n")
    report.append("## Dedup results\n")
    report.append(f"- Unique papers: **{len(masters)}**")
    report.append(f"- With arXiv ID: {with_arxiv} ({100.0 * with_arxiv / len(masters):.1f}%)")
    report.append(f"- Without arXiv ID: {len(masters) - with_arxiv}")
    report.append(f"- In survey focus: {focus_count}\n")
    report.append("## Count by primary_category\n")
    for cat, n in cat_counts.most_common():
        report.append(f"- {cat}: {n}")
    report.append("\n## Role counts (after merge, by chosen role)\n")
    for role, n in sorted(role_counts.items(), key=lambda x: (ROLE_PRIORITY.get(x[0], 9), x[0])):
        report.append(f"- {role}: {n}")
    report.append("\n## Cross-repo overlaps\n")
    report.append(f"- Merged rows spanning >=2 repos: {len(multi)}")
    for combo, n in overlap_counter.most_common(10):
        report.append(f"- {combo}: {n}")
    report.append("\n## Anchor QA (each must be ONE row with correct title)\n")
    for res in anchor_results:
        status = "PASS" if res["pass"] else "FAIL"
        report.append(f"- {status} {res['arxiv_id']} expected~{res['expected']}: "
                      f"rows={res['rows']} title={res['title']!r}")
    report.append("\n## Short-name collision QA\n")
    report.append(f"- Distinct arXiv IDs sharing a short name (NOT merged, expected): {len(short_name_collisions)}")
    for name, ids in sorted(short_name_collisions.items())[:12]:
        report.append(f"  - {name!r}: {ids}")
    report.append(f"- Duplicate-master anomalies (same arXiv in >1 master): {len(collisions)}")
    report.append("\n## Sample: 10 merged multi-source rows\n")
    for m in multi[:10]:
        report.append(f"- #{m['master_id']} [{m['arxiv_id'] or m['id_type']}] "
                      f"{m['title_en']!r} repos={'+'.join(m['_repos'])} "
                      f"roles={m['all_role_labels']} focus={m['in_survey_focus']} "
                      f"rank={m['priority_rank']}")
    (DEDUP / "dedup_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    summary = {
        "input_counts": input_counts,
        "total_input": total_in,
        "unique_papers": len(masters),
        "with_arxiv": with_arxiv,
        "without_arxiv": len(masters) - with_arxiv,
        "arxiv_coverage_pct": round(100.0 * with_arxiv / len(masters), 2),
        "in_survey_focus": focus_count,
        "primary_category_counts": dict(cat_counts.most_common()),
        "role_counts": {k: v for k, v in role_counts.items()},
        "cross_repo_overlap_counts": dict(overlap_counter.most_common()),
        "anchor_qa": anchor_results,
        "anchors_pass": all(r["pass"] for r in anchor_results),
        "duplicate_arxiv_masters": collisions,
        "short_name_collisions_not_merged": short_name_collisions,
        "outputs": {
            "csv": str(DEDUP / "dedup_master.csv"),
            "xlsx": str(DEDUP / "dedup_master.xlsx"),
            "report": str(DEDUP / "dedup_report.md"),
        },
    }
    (DEDUP / "dedup_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Input rows: {total_in}; unique masters: {len(masters)}")
    print(f"With arXiv: {with_arxiv}; without: {len(masters) - with_arxiv}")
    print("Categories:", dict(cat_counts.most_common()))
    print("Roles:", dict(role_counts))
    print("Anchor QA:", [(r["arxiv_id"], r["pass"], r["title"][:50]) for r in anchor_results])
    print("Duplicate-arXiv masters:", collisions)
    print("Multi-source rows:", len(multi))
    return 0 if all(r["pass"] for r in anchor_results) and not collisions else 1


if __name__ == "__main__":
    sys.exit(main())
