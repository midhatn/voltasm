#!/usr/bin/env python3
"""Repository hygiene & public polish gate for voltasm."""
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {".git", "build", "__pycache__"}
TEXT_EXTS = {
    ".md", ".py", ".sh", ".yml", ".yaml", ".json",
    ".asm", ".inc", ".sass", ".txt", "",
}

FORBIDDEN_PATTERNS = [
    ("private-ip", re.compile(r"\b(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b")),
    ("hostname-ws1", re.compile(r"(?<![A-Za-z0-9])ws1(?![A-Za-z0-9])", re.I)),
    ("local-home-path", re.compile(r"/home/[A-Za-z0-9_.-]+")),
    ("local-mnt-path", re.compile(r"/mnt/[A-Za-z0-9_.-]+")),
    ("windows-user-path", re.compile(r"[A-Za-z]:[/\\]Users[/\\]")),
    ("secret-token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})\b")),
    ("legacy-gold-tier", re.compile(r"\b(?:(?:V100-)?FP6-Gold|PTQ-Gold)\b", re.I)),
    ("old-binary-name", re.compile(r"\basm-llm-qwen38(?:-prof)?\b|AsmLlm", re.I)),
    ("internal-round-tag", re.compile(r"\bRound\s+\d+\b")),
    ("agentic-note", re.compile(r"\b(?:subagent|DeepCoder|plan_dag)\b|scratch/", re.I)),
    ("unverified-xid-claim", re.compile(r"0`?\s+new\s+(?:kernel\s+)?Xids", re.I)),
]

# Files that define or test these checks themselves are excluded from pattern self-match.
SELF_EXEMPT = {"tests/check_hygiene.py"}

# Prose markdown files checked for opaque roadmap labels, banned arch names, old binary names, and broken links
PROSE_DOCS = [
    "README.md",
    "CHANGELOG.md",
    "THIRD_PARTY_LICENSES.md",
    "NOTICE",
    "toolchain/README.md",
    "examples/README.md",
]

DOC_BANNED_PATTERNS = [
    (
        "banned-post-ampere-arch",
        re.compile(
            r"\b(?:SM89|SM90|SM100|SM120|Hopper|Ada(?:\s+Lovelace)?|AD10\d"
            r"|H100|H200|B100|B200|GB200|Blackwell|RTX\s*(?:40[89]0|5090)|L40S)\b"
            r"|\bNVIDIA\s+L40\b",
            re.I,
        ),
    ),
    ("legacy-gold-tier", re.compile(r"\b(?:(?:V100-)?FP6-Gold|PTQ-Gold)\b", re.I)),
    ("unverified-xid-claim", re.compile(r"0`?\s+new\s+(?:kernel\s+)?Xids", re.I)),
    ("old-binary-name", re.compile(r"\basm-llm-qwen38(?:-prof)?\b|AsmLlm", re.I)),
]


def strip_code_spans(line):
    return re.sub(r"`[^`]*`", "", line)


def check_required_files(errors):
    for rel in (
        "LICENSE",
        "THIRD_PARTY_LICENSES.md",
        "NOTICE",
        "README.md",
        "CHANGELOG.md",
        "Makefile",
        "toolchain/PROVENANCE.json",
    ):
        p = REPO_ROOT / rel
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"missing or empty required file: {rel}")

    lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8") if (REPO_ROOT / "LICENSE").is_file() else ""
    if "Midhat Nashar" not in lic:
        errors.append("LICENSE missing copyright holder: Midhat Nashar")

    third_party = (
        (REPO_ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
        if (REPO_ROOT / "THIRD_PARTY_LICENSES.md").is_file()
        else ""
    )
    if "Alexey Fateev" not in third_party or "Permission is hereby granted, free of charge" not in third_party:
        errors.append("THIRD_PARTY_LICENSES.md missing upstream MIT notice for Alexey Fateev")

    notice = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8") if (REPO_ROOT / "NOTICE").is_file() else ""
    if "alesha-pro/llm.asm" not in notice or "cb3d23c" not in notice or "Alexey Fateev" not in notice:
        errors.append("NOTICE missing upstream attribution to alesha-pro/llm.asm @ cb3d23c")


def check_patterns_and_crlf(errors):
    checked = 0
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        rel = "/".join(rel_parts)
        if rel == "voltasm":
            continue
        if path.suffix not in TEXT_EXTS and path.name not in ("Makefile", "LICENSE", "NOTICE", ".gitignore"):
            continue
        raw = path.read_bytes()
        if b"\r\n" in raw:
            errors.append(f"CRLF line endings found in {rel}")
        if rel in SELF_EXEMPT:
            continue
        text = raw.decode("utf-8", errors="replace")
        checked += 1
        for lineno, line in enumerate(text.splitlines(), 1):
            for tag, rx in FORBIDDEN_PATTERNS:
                if rx.search(line):
                    errors.append(f"[{tag}] {rel}:{lineno}: {line.strip()[:120]}")
    return checked


def check_docs_links_and_roadmap_labels(errors):
    doc_files = [REPO_ROOT / r for r in PROSE_DOCS if (REPO_ROOT / r).is_file()]
    docs_dir = REPO_ROOT / "docs"
    if docs_dir.is_dir():
        doc_files.extend(sorted(docs_dir.glob("*.md")))

    roadmap_rx = re.compile(
        r"\b(?:Experiment\s+Q\d+[a-d]?|Q(?:7[ab]|9a|10c|14[a-d]|15b|1[89][a-d]?|2\d[a-d]?|3[0-79][a-d]?|[4-9]\d[a-d]?)"
        r"|M6[- ]?Lite|Track\s+[A-D]{1,2}|P[0-5]-\d{1,2}|Wave\s+[1-9]\d*)\b(?!_(?:K|0|1)\b)",
        re.I,
    )
    non_changelog_internal_rx = re.compile(r"\bFIX[1-9]\b")
    link_rx = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    links_checked = 0

    for doc in doc_files:
        rel = "/".join(doc.relative_to(REPO_ROOT).parts)
        in_fence = False
        for lineno, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            for tag, rx in DOC_BANNED_PATTERNS:
                if rx.search(line):
                    errors.append(f"[{tag}] {rel}:{lineno}: {line.strip()[:120]}")
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            prose = strip_code_spans(line)
            if roadmap_rx.search(prose):
                errors.append(
                    f"[opaque-roadmap-label] {rel}:{lineno}: {line.strip()[:120]}"
                )
            if rel != "CHANGELOG.md" and non_changelog_internal_rx.search(prose):
                errors.append(
                    f"[internal-fix-tag] {rel}:{lineno}: {line.strip()[:120]}"
                )
            for m in link_rx.finditer(line):
                target = m.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target_path = target.split("#", 1)[0]
                if not target_path:
                    continue
                resolved = (doc.parent / target_path).resolve()
                links_checked += 1
                if not resolved.exists():
                    errors.append(f"[broken-link] {rel}:{lineno}: {target}")
    return len(doc_files), links_checked


def check_descriptive_filenames(errors):
    opaque_name_rx = re.compile(
        r"^(?:kernels_(?:q\d+|pr\d+|p[1-9]_|track|top\d+)|(?:pr|top)\d+_|test_pr\d+)",
        re.I,
    )
    m_lite_rx = re.compile(r"(?:^|_)m\d+lite(?:_|\.)", re.I)
    for sub in ("engine", "tools", "tests"):
        root = REPO_ROOT / sub
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(REPO_ROOT).parts
            if any(part in SKIP_DIRS for part in rel_parts):
                continue
            name = path.name
            if opaque_name_rx.search(name) or m_lite_rx.search(name):
                rel = "/".join(rel_parts)
                errors.append(f"[opaque-filename] {rel}: use a descriptive domain filename")


def main():
    errors = []
    check_required_files(errors)
    check_descriptive_filenames(errors)
    n_files = check_patterns_and_crlf(errors)
    n_docs, n_links = check_docs_links_and_roadmap_labels(errors)
    if errors:
        for e in errors:
            print(f"HYGIENE FAIL: {e}", file=sys.stderr)
        sys.exit(1)
    print(
        f"HYGIENE OK: {n_files} files scanned, {n_docs} docs / {n_links} relative links verified, "
        f"0 leaked paths/IPs/secrets, 0 CRLF, 0 opaque roadmap labels, LICENSE & NOTICE valid."
    )


if __name__ == "__main__":
    main()
