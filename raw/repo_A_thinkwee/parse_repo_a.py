#!/usr/bin/env python3
"""Wave 1a parser for thinkwee/AwesomeOPD README.

Extracts every entry row from the main Markdown tables, enriches it with
technical-detail / strictness-note blocks from <details>, applies role labels,
and writes extracts/repo_A_entries.csv.
"""

import csv
import json
import os
import re
from collections import Counter

BASE = "D:/codes/opd_survey"
README = os.path.join(BASE, "raw", "repo_A_thinkwee", "README.md")
OUT = os.path.join(BASE, "extracts", "repo_A_entries.csv")

COLUMNS = [
    "repo", "section_path", "arxiv_id_raw", "title_en_raw", "one_line_note",
    "url", "authors", "year", "tags", "role_label", "confidence", "extra_json",
]

FOUNDATION_IDS = {
    "2306.13649",  # GKD
    "2306.08543",  # MiniLLM
    "2505.09388",  # Qwen3
    "2511.10643",  # GAD
    "2310.08461",  # DistillSpec
    "2601.18734",  # OPSD
    "2602.12125",  # G-OPD
}
FOUNDATION_NAMES = {"gkd", "minillm", "thinking machines", "thinkingmachines", "qwen3", "gad", "distillspec", "opsd", "g-opd"}
POSITION_IDS = {"2606.30445"}  # explicitly flagged as a position/theory paper

SURVEY_RE = re.compile(r"\b(survey|review|overview|brief overview|analysis of the field|state of the field|bibliometry)\b", re.I)
POSITION_RE = re.compile(r"\b(position paper|position/theory|theoretical|theory paper|research agenda|we argue|manifest|stance|agenda)\b", re.I)
FOUNDATION_TEXT_RE = re.compile(r"\b(seminal|seed paper|seed)\b", re.I)

STOPWORDS = {"the", "and", "for", "with", "from", "that", "this", "into", "via", "are", "was", "not", "but", "its", "how", "what", "when", "does", "can", "over", "out", "you", "use", "using", "paper", "repo", "github", "http", "https", "com", "www", "arxiv", "abs", "org"}


def strip_emoji(s):
    s = s.strip()
    # drop leading characters that are not letters/digits (emoji, symbols)
    s = re.sub(r"^[^A-Za-z0-9]+", "", s)
    return s.strip()


def md_to_text(s):
    """Remove markdown link/bold/code syntax, keeping display text."""
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)  # links -> text
    s = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", s)
    s = s.replace("**", "").replace("__", "")
    s = s.replace("`", "")
    s = re.sub(r"<[^>]+>", " ", s)  # html tags
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def first_link_text(cell):
    m = re.search(r"\[([^\]]+)\]\(([^)]+)\)", cell)
    if m:
        return m.group(1), m.group(2)
    m = re.search(r"\((https?://[^)]+)\)", cell)
    if m:
        return "", m.group(1)
    return "", ""


def all_urls(text):
    return re.findall(r"https?://[^\s)\]]+", text)


def split_row(line):
    """Split a markdown table row into cells, tolerating escaped pipes."""
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    body = body.replace("\\|", "\u0001")
    cells = [c.strip() for c in body.split("|")]
    return [c.replace("\u0001", "|") for c in cells]


def is_separator(cells):
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in cells if c.strip() != "")


ARXIV_RE = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(?!\d)")


def extract_arxiv_ids(text):
    ids = []
    for m in ARXIV_RE.finditer(text):
        v = m.group(1)
        if v not in ids:
            ids.append(v)
    return ids


def infer_year(ids, date_cell):
    if ids:
        yy = int(ids[0][:2])
        return str(2000 + yy)
    m = re.search(r"\b(19|20)\d{2}\b", date_cell)
    return m.group(0) if m else ""


def tokens(s):
    words = re.findall(r"[a-z0-9]+", s.lower())
    return {w for w in words if len(w) >= 3 and w not in STOPWORDS}


def overlap_score(key, text):
    kt = tokens(key)
    tt = tokens(text)
    if not kt or not tt:
        return 0.0
    return len(kt & tt) / max(1, len(kt))


# ---------------------------------------------------------------- parse curator picks
def parse_curator_picks(lines):
    picks = []
    in_picks = False
    for line in lines:
        if line.startswith("## ") and "Curator" in line:
            in_picks = True
            continue
        if in_picks and line.startswith("## "):
            break
        if in_picks:
            for url in all_urls(line):
                m = re.search(r"(\d{4}\.\d{4,5})", url)
                if m:
                    picks.append(m.group(1))
                else:
                    picks.append(md_to_text(line))
    return picks


# ---------------------------------------------------------------- main parse
lines = open(README, "r", encoding="utf-8").read().splitlines()
curator_picks = parse_curator_picks(lines)

entries = []
detail_blocks = []  # {section, summary, rows:list, strictness:list}

section = ""
subsection = ""
in_details = False
block = None
in_main_table = False
main_headers = None

for lineno, line in enumerate(lines, 1):
    stripped = line.strip()

    # ---- section / subsection tracking
    if stripped.startswith("## ") and not stripped.startswith("### "):
        section = strip_emoji(stripped[3:])
        subsection = ""
        in_main_table = False
    elif stripped.startswith("### "):
        subsection = strip_emoji(stripped[4:])
        in_main_table = False

    # ---- details blocks
    if "<details>" in stripped:
        in_details = True
        block = {"section": section, "subsection": subsection, "summary": "", "header": None, "rows": [], "strictness": []}
        in_main_table = False
        continue
    if in_details and "<summary>" in stripped:
        m = re.search(r"<summary>(.*?)</summary>", stripped, re.S)
        block["summary"] = md_to_text(m.group(1)) if m else ""
        continue
    if in_details and "</details>" in stripped:
        if block["rows"] or block["strictness"]:
            detail_blocks.append(block)
        in_details = False
        block = None
        continue

    if in_details:
        if stripped.startswith("|"):
            cells = split_row(stripped)
            if is_separator(cells):
                continue
            if re.search(r"\b(Method|Resource)\b", cells[0]) and any("Note" in c for c in cells):
                block["header"] = cells  # detail table header
                continue
            if len(cells) >= 2 and cells[0].strip():
                block["rows"].append({"name": cells[0].strip(), "cells": cells})
        elif stripped.startswith("- ") or stripped.startswith("* "):
            block["strictness"].append(stripped[2:].strip())
        continue

    # ---- main entry tables
    if stripped.startswith("|"):
        cells = split_row(stripped)
        if is_separator(cells):
            continue
        if cells and "Resource" in cells[0]:
            # main entry table header (has Stars / Paper / OPD Code Path)
            in_main_table = True
            main_headers = cells
            continue
        if in_main_table and cells and cells[0].startswith("["):
            if len(cells) < 6:
                print(f"WARN line {lineno}: only {len(cells)} cells: {stripped[:100]}")
                # pad
                cells = cells + [""] * (6 - len(cells))
            resource, stars, date_cell, org, paper_cell, title_cell = cells[:6]
            fname, furl = first_link_text(resource)
            fname = md_to_text(fname)
            title_text = md_to_text(title_cell)
            note_full = title_cell

            # title = full displayed name (trailing inline labels removed);
            # note = descriptive tail after the first em/en dash, if any.
            parts = re.split(r"\s+[—–]\s+", title_text, maxsplit=1)
            note_rest = parts[1].strip() if len(parts) > 1 else ""
            title_raw = re.sub(r"\s*\([^()]*\)\s*$", "", title_text).strip()
            if not title_raw:
                title_raw = fname

            ids = extract_arxiv_ids(stripped)
            id_raw = "; ".join(ids)

            # url: prefer arxiv abs link for first id, then paper cell links,
            # then resource link.
            urls = all_urls(paper_cell) + all_urls(resource) + all_urls(title_cell)
            url = ""
            if ids:
                for u in urls:
                    if ids[0] in u and "arxiv.org" in u:
                        url = u.rstrip(".,;)")
                        break
                if not url:
                    url = f"https://arxiv.org/abs/{ids[0]}"
            if not url and urls:
                url = urls[0].rstrip(".,;)")
            if not url and furl:
                url = furl

            # tags
            tags = []
            text_lower = stripped.lower()
            if re.search(r"seminal", text_lower):
                tags.append("Seminal")
            if re.search(r"\bseed\b|seed paper", text_lower):
                tags.append("seed")
            if SURVEY_RE.search(title_text):
                tags.append("survey")
            if POSITION_RE.search(title_text):
                tags.append("Position")
            if "**" in title_cell:
                tags.append("bold")
            if "cross-list" in text_lower:
                tags.append("cross-list")
            if re.search(r"\b(diagnostic|negative result|analysis)\b", text_lower):
                tags.append("diagnostic")
            if any(k in text_lower for k in ("framework", "toolkit")) or "Frameworks" in section:
                tags.append("framework")
            if "Industrial" in section:
                tags.append("industrial")
            if "White-Box" in section:
                tags.append("white-box")
            if "Black-Box" in section:
                tags.append("black-box")
            if "OPSD" in section:
                tags.append("OPSD")
            if "Speculative" in section:
                tags.append("specdec")
            # parenthetical inline labels
            for pm in re.findall(r"\(([^()]{1,60})\)", title_cell):
                for bit in re.split(r"[·/]", pm):
                    bit = md_to_text(bit).strip()
                    if bit and len(bit) < 30 and bit.lower() not in [t.lower() for t in tags]:
                        tags.append(bit)
            if ids and any(i in curator_picks for i in ids):
                tags.append("curator_pick")
            elif fname and any(fname.lower() in str(p).lower() for p in curator_picks):
                tags.append("curator_pick")

            # aliases / relations
            aliases = []
            am = re.search(r"(?:not the same paper as|alias(?:es)?|aka|companion to|cross-listed as)\s+(.{5,120})", title_text, re.I)
            if am:
                aliases.append(am.group(1).strip().rstrip(".;)"))

            # role label
            role = "core"
            conf = "high"
            if "Industrial" in section or "Frameworks" in section:
                role, conf = "other", "high"
                if ids and any(i in FOUNDATION_IDS for i in ids):
                    role, conf = "foundation", "medium"
            elif "Surveys" in section:
                if SURVEY_RE.search(title_text):
                    role, conf = "survey", "high"
                elif ids and any(i in FOUNDATION_IDS for i in ids) or fname.lower() in FOUNDATION_NAMES or FOUNDATION_TEXT_RE.search(title_text):
                    role, conf = "foundation", "high"
                elif POSITION_RE.search(title_text) or (ids and any(i in POSITION_IDS for i in ids)):
                    role, conf = "position", "high"
                else:
                    role, conf = "core", "medium"
            else:
                # other method sections are core; explicit foundation list wins
                if ids and any(i in FOUNDATION_IDS for i in ids) or fname.lower() in FOUNDATION_NAMES:
                    role, conf = "foundation", "high"
                else:
                    role, conf = "core", "high"

            one_line = note_rest if note_rest else title_text
            section_path = section if not subsection else f"{section} / {subsection}"

            entries.append({
                "repo": fname,
                "section_path": section_path,
                "arxiv_id_raw": id_raw,
                "title_en_raw": title_raw,
                "one_line_note": one_line,
                "url": url,
                "authors": "",
                "year": infer_year(ids, date_cell),
                "tags": "; ".join(dict.fromkeys(tags)),
                "role_label": role,
                "confidence": conf,
                "_section": section,
                "_note_text": title_text + " " + note_rest,
                "_extra": {"aliases": aliases} if aliases else {},
            })
        elif stripped == "" :
            in_main_table = False
            main_headers = None
    elif stripped.startswith("<details>"):
        in_main_table = False

# ---------------------------------------------------------------- attach detail blocks
for block in detail_blocks:
    sec = block["section"]
    candidates = [e for e in entries if e["_section"] == sec]
    if not candidates:
        continue
    for row in block["rows"]:
        name = row["name"]
        best, best_score = None, 0.0
        for e in candidates:
            s = max(
                overlap_score(name, e["repo"]),
                overlap_score(name, e["_note_text"]),
            )
            # bonus for exact id in cell text
            if e["arxiv_id_raw"]:
                for aid in e["arxiv_id_raw"].split("; "):
                    if aid and aid in " ".join(row["cells"]):
                        s = max(s, 1.0)
            if s > best_score:
                best, best_score = e, s
        if best is not None and best_score >= 0.5:
            header = block["header"]
            if header and len(header) == len(row["cells"]):
                detail = {header[i]: row["cells"][i] for i in range(len(header))}
            else:
                detail = {"columns": row["cells"]}
            best["_extra"].setdefault("technical_details", []).append(detail)
            # detail text can supply extra inline labels / role signals
            detail_text = " ".join(str(v) for v in detail.values())
            if re.search(r"seminal|seed paper", detail_text, re.I) and "Seminal" not in best["tags"]:
                best["tags"] = ("Seminal; " + best["tags"]).strip("; ")
            if (best["role_label"] == "core" and "Surveys" in best["_section"]
                    and POSITION_RE.search(detail_text)):
                best["role_label"] = "position"
                best["confidence"] = "high"
    for bullet in block["strictness"]:
        best, best_score = None, 0.0
        for e in candidates:
            s = max(overlap_score(bullet, e["repo"]), overlap_score(bullet, e["_note_text"]))
            if s > best_score:
                best, best_score = e, s
        if best is not None and best_score >= 0.5:
            best["_extra"].setdefault("strictness_notes", []).append(bullet)

# ---------------------------------------------------------------- write CSV
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(COLUMNS)
    for e in entries:
        extra = dict(e["_extra"])
        row = []
        for col in COLUMNS:
            if col == "extra_json":
                row.append(json.dumps(extra, ensure_ascii=False, separators=(",", ":")) if extra else "")
            else:
                row.append(e.get(col, ""))
        w.writerow(row)

# ---------------------------------------------------------------- validation
print(f"Total rows written: {len(entries)}")
print("By role_label:", dict(Counter(e["role_label"] for e in entries)))
print("By top-level section:")
for sec, cnt in Counter(e["_section"] for e in entries).most_common():
    print(f"  {cnt:4d}  {sec}")

anchors = ["2306.13649", "2306.08543", "2604.00626", "2601.18734", "2505.09388"]
print("Anchor check:")
for a in anchors:
    hits = [e for e in entries if a in e["arxiv_id_raw"]]
    print(f"  {a}: {'OK' if hits else 'MISSING'} ({len(hits)} row(s))" +
          (f" -> {hits[0]['role_label']} / {hits[0]['repo']}" if hits else ""))
