#!/usr/bin/env python3
"""Wave 1a parser for chrisliu298/awesome-on-policy-distillation README.

Extracts every paper/entry row (list entries, Technical Reports table,
Frameworks/Implementations tables) into extracts/repo_B_entries.csv.

Taxonomy tables are intentionally skipped: their rows are cross-cutting
category summaries containing compact link lists, not paper entries
(no title/year/note row format).
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
README = BASE / "README.md"
OUT = BASE.parent.parent / "extracts" / "repo_B_entries.csv"

FIELDS = [
    "repo", "section_path", "arxiv_id_raw", "title_en_raw", "one_line_note",
    "url", "authors", "year", "tags", "role_label", "confidence", "extra_json",
]

REPO = "chrisliu298/awesome-on-policy-distillation"

ARXIV_RE = re.compile(
    r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}|[a-z-]+(?:\.[A-Za-z]{2})?/\d{7})",
    re.I,
)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
BULLET_RE = re.compile(
    r"^- \[(?P<title>[^\]]+)\]\((?P<url>[^)]+)\)\s*"
    r"(?:\*\((?P<year>\d{4})\)\*)?\s*"
    r"(?:[—–]\s*)?(?P<note>.*)$"
)
CODE_SUFFIX_RE = re.compile(r"\s*\(\[Code\]\([^)]+\)\)\s*$")
SECTION_RE = re.compile(r"^## (.+)$")
SUBSECTION_RE = re.compile(r"^### (.+)$")
TABLE_ROW_RE = re.compile(r"^\|(.+)\|\s*$")

# Explicitly foundational works, by arXiv id (Foundations subsection is
# handled separately by subsection name).
FOUNDATION_IDS = {
    "2306.08543",  # MiniLLM
    "2306.13649",  # GKD
    "2608.16647",  # Every Coin Has Two Sides
    "2609.32722",  # Scaling Properties
    "2402.03898",  # DistiLLM
    "2602.12125",  # ExOPD / G-OPD
    "2402.12030",  # ULD
    "1803.03835",  # precursor: Kickstarting Deep RL
    "2009.07253",  # precursor: Autoregressive KD through Imitation Learning
    "2209.15189",  # precursor: Learning by Distilling Context
}

SURVEY_TITLE_RE = re.compile(
    r"\b(survey|review|overview|unified view|understanding|tutorial|guide|"
    r"state of the art|synthesis)\b",
    re.I,
)

# Strong, explicit stance/agenda signals take precedence over generic
# "survey" keywords (e.g. the four-axis failure-modes taxonomy essay).
POSITION_STRONG_RE = re.compile(
    r"four-axis failure-modes taxonomy|promise, pitfalls, and prospects|"
    r"position paper|we argue|argues? .{0,80}highest-leverage|"
    r"organizes? (?:recent )?\w+ failure analyses",
    re.I,
)
POSITION_SOFT_RE = re.compile(
    r"research agenda|argues? that|stake(s|d)? a position|manifesto|"
    r"prospects\b|critical review",
    re.I,
)

SKIP_SECTIONS = {"Contents", "Start Here", "Acknowledgments", "Contributing", "Citation"}
TABLE_SKIP_SECTIONS = {"Contents", "Taxonomy", "Acknowledgments", "Contributing", "Citation"}


def arxiv_id(text: str) -> str:
    m = ARXIV_RE.search(text)
    return m.group(1) if m else ""


def first_url(cell: str) -> str:
    links = MD_LINK_RE.findall(cell)
    return links[0][1] if links else ""


def slugify(text: str) -> str:
    s = text.lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")


def section_path(section: str, subsection: str) -> str:
    return f"{section} > {subsection}" if subsection else section


def role_for(section: str, subsection: str, aid: str, title: str, note: str) -> tuple[str, str]:
    """Return (role_label, reason)."""
    if aid in FOUNDATION_IDS:
        return "foundation", "explicitly foundational arXiv id"
    if section == "Surveys and Essays":
        text = f"{title} {note}"
        if POSITION_STRONG_RE.search(text):
            return "position", "stance/agenda signal in title or note"
        if SURVEY_TITLE_RE.search(text):
            return "survey", "survey/review/overview keyword"
        if POSITION_SOFT_RE.search(text):
            return "position", "agenda/stance signal in note"
        return "survey", "section default"
    if section == "Core OPD Papers":
        if subsection == "Foundations":
            return "foundation", "Foundations subsection"
        return "core", "core OPD papers subsection"
    if section in ("Adjacent and Enabling Work", "Domain Extensions"):
        return "core", f"core with {section.lower()} tag"
    if section in ("Technical Reports and Industrial Recipes", "Frameworks and Implementations"):
        return "other", "technical report / framework or tool"
    return "core", "default"


def build_tags(section: str, subsection: str, role: str, aid: str, code_url: str,
               note: str, url: str) -> list[str]:
    tags: list[str] = []
    if aid:
        tags.append("arXiv")
    if code_url:
        tags.append("Code")
    if role in ("foundation", "survey", "position", "core", "other"):
        tags.append(role)
    if section == "Surveys and Essays" and subsection == "Essays, Blog Posts, and Walkthroughs":
        tags.append("essay")
    if section == "Adjacent and Enabling Work":
        tags.append("adjacent")
        if subsection:
            tags.append(f"adjacent:{slugify(subsection)}")
    if section == "Domain Extensions":
        tags.append(f"domain:{slugify(subsection) or 'general'}")
    if section == "Technical Reports and Industrial Recipes":
        tags.append("industrial")
    if section == "Frameworks and Implementations":
        tags.append("framework")
        if "github.com" in url or "repo" in note.lower():
            tags.append("repo")
    return tags


def make_row(section: str, subsection: str, title: str, url: str, note: str,
             year: str, aid: str, code_url: str, line_no: int) -> dict[str, str]:
    section_name = section_path(section, subsection)
    role, reason = role_for(section, subsection, aid, title, note)
    tags = build_tags(section, subsection, role, aid, code_url, note, url)
    confidence = "high" if aid and year else "medium"
    extra = {
        "notes": note,
        "taxonomy_labels": [section, subsection, role] if subsection else [section, role],
        "subsection": subsection,
        "role_reason": reason,
        "source_line": line_no,
    }
    if code_url:
        extra["code_url"] = code_url
    return {
        "repo": REPO,
        "section_path": section_name,
        "arxiv_id_raw": aid,
        "title_en_raw": title,
        "one_line_note": note,
        "url": url,
        "authors": "",
        "year": year,
        "tags": ";".join(tags),
        "role_label": role,
        "confidence": confidence,
        "extra_json": json.dumps(extra, ensure_ascii=False),
    }


def parse() -> list[dict[str, str]]:
    lines = README.read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, str]] = []
    section = subsection = ""
    stats = Counter()

    for line_no, line in enumerate(lines, 1):
        m = SECTION_RE.match(line)
        if m:
            section, subsection = m.group(1).strip(), ""
            continue
        m = SUBSECTION_RE.match(line)
        if m:
            subsection = m.group(1).strip()
            continue

        if not line.strip():
            continue

        # --- Markdown list entries ---
        if line.startswith("- [") and section not in SKIP_SECTIONS:
            m = BULLET_RE.match(line)
            if not m:
                stats["unparsed_bullet"] += 1
                print(f"WARN unparsed bullet at line {line_no}: {line[:120]}")
                continue
            title = m.group("title").strip()
            url = m.group("url").strip()
            year = (m.group("year") or "").strip()
            note = (m.group("note") or "").strip()
            code_url = ""
            code_match = CODE_SUFFIX_RE.search(note)
            if code_match:
                links = MD_LINK_RE.findall(code_match.group(0))
                if links:
                    code_url = links[0][1]
                note = CODE_SUFFIX_RE.sub("", note).strip()
            aid = arxiv_id(url)
            rows.append(make_row(section, subsection, title, url, note, year, aid, code_url, line_no))
            stats["bullet"] += 1
            continue

        # --- Table rows ---
        if line.startswith("|") and section not in TABLE_SKIP_SECTIONS:
            tm = TABLE_ROW_RE.match(line)
            if not tm:
                continue
            cells = [c.strip() for c in tm.group(1).split("|")]
            if not cells:
                continue
            if section == "Technical Reports and Industrial Recipes":
                # Year | System | OPD Usage | Link
                if not re.fullmatch(r"20\d\d", cells[0]):
                    continue  # header / separator
                year, title, note, link_cell = cells[0], cells[1], cells[2], cells[3]
                url = first_url(link_cell)
                aid = arxiv_id(url)
                rows.append(make_row(section, subsection, title, url, note, year, aid, "", line_no))
                stats["technical_report"] += 1
            elif section == "Frameworks and Implementations":
                # Framework | Description | Link(s)
                if cells[0].lower() in ("framework", "---") or cells[0].startswith("-"):
                    continue
                if len(cells) < 3 or not MD_LINK_RE.search(cells[-1]):
                    continue
                title, note, link_cell = cells[0], cells[1], cells[-1]
                url = first_url(link_cell)
                aid = arxiv_id(url)
                rows.append(make_row(section, subsection, title, url, note, "", aid, "", line_no))
                stats["framework_table"] += 1

    print("Parse stats:", dict(stats))
    return rows


def main() -> None:
    rows = parse()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {OUT}")
    print("Roles:", dict(Counter(r["role_label"] for r in rows)))
    print("Top-level sections:", dict(Counter(r["section_path"].split(" > ")[0] for r in rows)))
    anchors = ["2306.08543", "2306.13649", "2604.00626", "2601.18734", "2505.09388"]
    for a in anchors:
        hits = [r["title_en_raw"] for r in rows if r["arxiv_id_raw"] == a]
        print(f"Anchor {a}: {'OK ' + hits[0][:60] if hits else 'MISSING'}")


if __name__ == "__main__":
    main()
