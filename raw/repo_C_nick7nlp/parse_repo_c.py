#!/usr/bin/env python3
"""Wave 1a extraction for repo_C: nick7nlp/Awesome-LLM-On-Policy-Distillation.

Reads the locally fetched raw files (README.md + resources/catalog.json) and emits
one CSV row per catalog entry, plus the companion survey that exists in README but
not in the catalog.  Writes D:/codes/opd_survey/extracts/repo_C_entries.csv.

Catalog schema discovered (362 entries):
  paper_id, arxiv_id, title, authors[], year, submitted, paper_url, description,
  objective, mechanism, home, code_urls[], code_status, source_version,
  latest_version (missing on the single non-arXiv blog entry).

README topic anchors map `home` -> human topic name; README <sub> lines carry the
role tags (Direct OPD, Hybrid OPD, Analysis, Background, Teacher-mediated RL,
Application / system report, Offline comparator, Interactive imitation).
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

RAW = Path(r"D:/codes/opd_survey/raw/repo_C_nick7nlp")
CATALOG = RAW / "resources" / "catalog.json"
README = RAW / "README.md"
OUTPUT = Path(r"D:/codes/opd_survey/extracts/repo_C_entries.csv")

REPO = "nick7nlp/Awesome-LLM-On-Policy-Distillation"

COLUMNS = [
    "repo",
    "section_path",
    "arxiv_id_raw",
    "title_en_raw",
    "one_line_note",
    "url",
    "authors",
    "year",
    "tags",
    "role_label",
    "confidence",
    "extra_json",
]

# Role labeling rules documented in the extra_json of each row.
POSITION_HINTS = re.compile(
    r"\bfalse promise\b|\bposition paper\b|\bwe argue\b|\bmanifesto\b", re.I
)
SURVEY_ID = "2604.00626"


def load_catalog():
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    return data


def topic_map_from_readme(readme_text):
    """Map catalog `home` values ('4'..'9','background') to README topic names."""
    mapping = {}
    # Each topic section opens with <a id="papers-X"></a> followed by a details
    # summary containing the human-readable topic name and entry count.
    pattern = re.compile(
        r'<a id="papers-([a-z0-9]+)"></a>.*?'
        r'<details><summary><strong>(.*?)</strong>&nbsp;·&nbsp;(\d+)</summary>',
        re.S | re.I,
    )
    for m in pattern.finditer(readme_text):
        mapping[m.group(1)] = {
            "name": re.sub(r"\s+", " ", m.group(2)).strip(),
            "readme_count": int(m.group(3)),
        }
    expected = {
        "4": "Objectives and update rules",
        "5": "Teacher and supervision construction",
        "6": "Data and training dynamics",
        "7": "Agentic and multi-turn distillation",
        "8": "Mechanisms, failures, and evaluation",
        "9": "Applications and systems",
        "background": "Foundations and related background",
    }
    for key, fallback in expected.items():
        if key not in mapping:
            mapping[key] = {"name": fallback, "readme_count": None}
    return mapping


def parse_readme_entries(readme_text):
    """Return (by_url, by_arxiv, by_title, stats) for README paper bullets."""
    lines = readme_text.splitlines()
    by_url, by_arxiv, by_title = {}, {}, {}
    stats = Counter()
    i = 0
    entry_re = re.compile(
        r"^-\s+\*\*\[(?P<title>.+?)\]\((?P<url>[^)]+)\)\*\*\s*$"
    )
    sub_re = re.compile(r"^\s*<sub>(?P<sub>.+?)</sub>\s*$")
    while i < len(lines):
        m = entry_re.match(lines[i])
        if not m:
            i += 1
            continue
        title, url = m.group("title").strip(), m.group("url").strip()
        role_tag, sub_date, code_urls, note = "", "", [], ""
        # next line: <sub>date · role · [Code](url)</sub>
        if i + 1 < len(lines):
            sm = sub_re.match(lines[i + 1])
            if sm:
                parts = [p.strip() for p in sm.group("sub").split("·")]
                if parts:
                    sub_date = parts[0]
                if len(parts) > 1:
                    role_tag = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", parts[1]).strip()
                for part in parts:
                    for cm in re.finditer(r"\[[^\]]*Code[^\]]*\]\(([^)]+)\)", part):
                        code_urls.append(cm.group(1))
                if any(re.search(r"\[Code", p) for p in parts):
                    stats["with_code"] += 1
                i += 1
                # following line: one-line note
                if i + 1 < len(lines) and lines[i + 1].strip():
                    note = lines[i + 1].strip()
                    i += 1
        arxiv_id = ""
        am = re.search(r"arxiv\.org/abs/([^\s?#]+)", url)
        if am:
            arxiv_id = am.group(1)
        record = {
            "title": title,
            "url": url,
            "arxiv_id": arxiv_id,
            "date": sub_date,
            "role_tag": role_tag,
            "code_urls": code_urls,
            "note": note,
        }
        stats["entries"] += 1
        if url:
            by_url[url] = record
        if arxiv_id:
            by_arxiv[arxiv_id] = record
        norm_title = re.sub(r"[^a-z0-9]+", "", title.lower())
        if norm_title:
            by_title[norm_title] = record
        i += 1
    return by_url, by_arxiv, by_title, stats


def cat_mechanism_to_role_tag(mechanism):
    """Fallback when a catalog entry has no matching README bullet."""
    return {
        "direct_opd": "Direct OPD",
        "hybrid_opd": "Hybrid OPD",
        "analysis": "Analysis",
        "background": "Background",
        "teacher_mediated_rl": "Teacher-mediated RL",
        "application": "Application / system report",
        "offline_distillation": "Offline comparator",
        "interactive_imitation": "Interactive imitation",
    }.get(mechanism, "")


def choose_role_label(home, section_path, role_tag, title, note):
    """Apply the Wave 1a role-labeling rules; return (label, reason, confidence)."""
    is_foundation = home == "background" or section_path == "Foundations and related background"
    if is_foundation:
        if POSITION_HINTS.search(title) or re.search(r"\bposition\b|\bstance\b|\bagenda\b", note, re.I):
            return "position", "stance/agenda signal in background-topic title/note", "medium"
        # The catalog's background topic contains no survey papers; the survey
        # for this repo is the companion 2604.00626, added from README below.
        return "foundation", "Foundations and related background topic", "high"
    return "core", "non-foundation topic: " + section_path, "high"


def survey_from_readme(readme_text):
    """Extract the companion survey (present in README/Citation, absent in catalog)."""
    title, authors, year = "", "", ""
    cb = re.search(
        r"@misc\{[^@]*?title\s*=\s*\{(?P<title>[^}]*)\}.*?"
        r"author\s*=\s*\{(?P<authors>[^}]*)\}.*?"
        r"year\s*=\s*\{(?P<year>\d{4})\}.*?"
        r"eprint\s*=\s*\{(?P<eprint>[^}]*)\}",
        readme_text,
        re.S | re.I,
    )
    if cb and cb.group("eprint") == SURVEY_ID:
        title = cb.group("title").strip()
        authors = "; ".join(a.strip() for a in cb.group("authors").split("and"))
        year = cb.group("year").strip()
    if not title:
        title = "A Survey of On-Policy Distillation for Large Language Models"
        authors = "Mingyang Song; Mao Zheng"
        year = "2026"
    return {
        "paper_id": SURVEY_ID,
        "arxiv_id": SURVEY_ID,
        "title": title,
        "authors": authors,
        "year": year,
        "url": "https://arxiv.org/abs/" + SURVEY_ID,
        "description": (
            "Companion survey of on-policy distillation; organizes the literature by "
            "objectives and update rules, teacher and supervision construction, and "
            "data and training dynamics. The reading list covers later work."
        ),
        "objective": "Synthesize and taxonomy the OPD literature (not a training method).",
        "mechanism": "survey",
        "home": "background",
        "code_urls": [],
        "code_status": "No repository listed",
        "source_version": "arXiv v4 (per README 'About the collection')",
        "latest_version": SURVEY_ID + "v4",
    }


def main():
    data = load_catalog()
    papers = data["papers"]
    readme_text = README.read_text(encoding="utf-8")
    topics = topic_map_from_readme(readme_text)
    by_url, by_arxiv, by_title, readme_stats = parse_readme_entries(readme_text)

    rows = []
    stats = Counter()
    warnings = []

    for e in papers:
        home = str(e.get("home") or "")
        section_path = topics.get(home, {}).get("name", home or "Unknown")
        arxiv_id_raw = e.get("arxiv_id") or ""
        url = e.get("paper_url", "")
        title = e.get("title", "")
        note = e.get("description", "")

        readme_hit = by_url.get(url) or by_arxiv.get(arxiv_id_raw)
        if not readme_hit:
            norm = re.sub(r"[^a-z0-9]+", "", title.lower())
            readme_hit = by_title.get(norm)
        if readme_hit:
            stats["readme_matched"] += 1
            role_tag = readme_hit["role_tag"] or cat_mechanism_to_role_tag(e.get("mechanism"))
            readme_note = readme_hit["note"]
            if readme_note and readme_note != note:
                stats["note_differs_from_readme"] += 1
        else:
            stats["readme_unmatched"] += 1
            role_tag = cat_mechanism_to_role_tag(e.get("mechanism"))
            warnings.append("README bullet not found for " + (arxiv_id_raw or e.get("paper_id", "?")))

        tags = []
        if role_tag:
            tags.append(role_tag)
        if e.get("code_urls"):
            tags.append("Code")
        if section_path:
            tags.append(section_path)

        role_label, role_reason, confidence = choose_role_label(
            home, section_path, role_tag, title, note
        )
        if arxiv_id_raw == SURVEY_ID:
            role_label, role_reason = "survey", "survey paper id " + SURVEY_ID
            confidence = "high"

        extra = {
            "paper_id": e.get("paper_id"),
            "mechanism": e.get("mechanism"),
            "home_section": e.get("home"),
            "submitted": e.get("submitted"),
            "objective": e.get("objective"),
            "code_urls": e.get("code_urls", []),
            "code_status": e.get("code_status"),
            "source_version": e.get("source_version"),
            "latest_version": e.get("latest_version"),
            "role_tag_source": "README <sub>" if readme_hit else "catalog.mechanism",
            "role_reason": role_reason,
            "topic_label": section_path,
            "in_readme": bool(readme_hit),
            "in_catalog": True,
        }
        rows.append(
            {
                "repo": REPO,
                "section_path": section_path,
                "arxiv_id_raw": arxiv_id_raw,
                "title_en_raw": title,
                "one_line_note": note or (readme_hit["note"] if readme_hit else ""),
                "url": url,
                "authors": "; ".join(e.get("authors") or []),
                "year": str(e.get("year") or ""),
                "tags": "; ".join(tags),
                "role_label": role_label,
                "confidence": confidence,
                "extra_json": json.dumps(extra, ensure_ascii=False, separators=(",", ":")),
            }
        )

    # Survey exists in README (intro + BibTeX) but not in catalog.json.
    survey = survey_from_readme(readme_text)
    survey_extra = {
        "paper_id": survey["paper_id"],
        "mechanism": "survey",
        "home_section": "background",
        "objective": survey["objective"],
        "code_urls": [],
        "code_status": "No repository listed",
        "source_version": survey["source_version"],
        "latest_version": survey["latest_version"],
        "role_tag_source": "README citation / intro",
        "role_reason": "companion survey; present in README, absent from catalog.json",
        "topic_label": topics["background"]["name"],
        "in_readme": True,
        "in_catalog": False,
    }
    rows.append(
        {
            "repo": REPO,
            "section_path": topics["background"]["name"],
            "arxiv_id_raw": SURVEY_ID,
            "title_en_raw": survey["title"],
            "one_line_note": survey["description"],
            "url": survey["url"],
            "authors": survey["authors"],
            "year": survey["year"],
            "tags": "survey; " + topics["background"]["name"],
            "role_label": "survey",
            "confidence": "high",
            "extra_json": json.dumps(survey_extra, ensure_ascii=False, separators=(",", ":")),
        }
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="raise")
        w.writeheader()
        w.writerows(rows)

    # ---- validation ----
    print("catalog entries:", len(papers))
    print("README parsed entries:", readme_stats["entries"], "(with code links:", readme_stats["with_code"], ")")
    print("rows written:", len(rows), "->", OUTPUT)
    print("role counts:", dict(Counter(r["role_label"] for r in rows)))
    print("topic counts:")
    for k, v in Counter(r["section_path"] for r in rows).most_common():
        print("   ", k, v)
    print("readme matched:", stats["readme_matched"], "unmatched:", stats["readme_unmatched"],
          "note differs:", stats["note_differs_from_readme"])
    anchors = ["2306.08543", "2306.13649", "2601.18734", SURVEY_ID, "2505.09388"]
    id_index = {}
    for r in rows:
        id_index.setdefault(r["arxiv_id_raw"], []).append(r)
    print("anchors:")
    for a in anchors:
        hits = id_index.get(a, [])
        print("   ", a, "FOUND" if hits else "MISSING",
              [(h["title_en_raw"][:60], h["role_label"], h["section_path"]) for h in hits])
    for wmsg in warnings[:20]:
        print("WARNING:", wmsg)
    if warnings:
        print("WARNING total:", len(warnings), "(see above)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
