#!/usr/bin/env python3
"""Check GitHub blob/tree links that point into Comfy repositories.

External GitHub links are skipped by validate-links.py (it only resolves
internal paths) and by `mint broken-links` (internal links only), so a link
into a renamed or deleted file/directory in another repo rots silently. This
script resolves the path part of every `github.com/<repo>/(blob|tree)/<ref>/...`
link against the repository's live Git tree (main/master refs only).

Usage:
  python3 .github/scripts/check-repo-links.py

Set GITHUB_TOKEN to raise the GitHub API rate limit (CI does this).
"""

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, unquote

REPOS = (
    "Comfy-Org/embedded-docs",
    "Comfy-Org/workflow_templates",
    "Comfy-Org/ComfyUI",
    "comfyanonymous/ComfyUI",
    "Comfy-Org/Comfy-Desktop",
    "Comfy-Org/ComfyUI-Manager",
    "Comfy-Org/docs",
    "Comfy-Org/comfy-cli",
    "Comfy-Org/comfy-skills",
    "Comfy-Org/ComfyUI_frontend",
)
BRANCH_REFS = ("main", "master")
DOC_SUFFIXES = (".md", ".mdx")

GITHUB_LINK_RE = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/"
    r"(blob|tree)/([^/]+)/(.+)$"
)
MD_LINK_RE = re.compile(r"\]\(([^)\n]+)\)")
# MDX components carry links in attributes too: <Card href="https://github.com/...">
HREF_RE = re.compile(r"""href\s*=\s*(?:"([^"]+)"|'([^']+)')""")
# [text](url "title") carries an optional title after the destination.
LINK_TITLE_RE = re.compile(r"""\s+(?:"[^"]*"|'[^']*')\s*$""")


def clean_destination(dest):
    dest = dest.strip()
    if dest.startswith("<"):
        dest = dest[1:].split(">", 1)[0]
    else:
        dest = LINK_TITLE_RE.sub("", dest)
    return dest.split("#", 1)[0].split("?", 1)[0].strip()


def iter_links(path):
    """Yield (line_number, destination) for markdown and MDX href links.

    `{...}` placeholders (e.g. `templates/{template_name}.json` in a spec
    example) are skipped, and fenced code blocks are deliberately NOT skipped:
    translated pages can carry a stray lone fence that would otherwise hide
    every later link (two zh built-in-node pages do exactly that before their
    Edit-on-GitHub link).
    """
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            destinations = [m.group(1) for m in MD_LINK_RE.finditer(line)]
            destinations += [m.group(1) or m.group(2) for m in HREF_RE.finditer(line)]
            for raw in destinations:
                dest = clean_destination(raw)
                if dest and "{" not in dest and "}" not in dest:
                    yield lineno, dest


def iter_files(root):
    skip_dirs = {".git", "node_modules", ".venv"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for name in filenames:
            if name.lower().endswith(DOC_SUFFIXES):
                yield Path(dirpath) / name


def fetch_tree(repo, ref, token):
    url = f"https://api.github.com/repos/{repo}/git/trees/{quote(ref, safe='')}?recursive=1"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "comfy-docs-repo-link-check",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
    if payload.get("truncated"):
        raise RuntimeError(f"{repo}@{ref}: GitHub tree response is truncated")
    files = set()
    dirs = set()
    for entry in payload.get("tree", []):
        path = entry["path"]
        if entry["type"] == "blob":
            files.add(path)
        elif entry["type"] == "tree":
            dirs.add(path)
    return files, dirs


def main():
    root = Path(__file__).resolve().parent.parent.parent
    token = os.environ.get("GITHUB_TOKEN", "")
    trees = {}
    dead = []
    checked = 0
    file_count = 0

    for path in iter_files(root):
        file_count += 1
        for lineno, dest in iter_links(path):
            match = GITHUB_LINK_RE.match(dest)
            if not match:
                continue
            repo = match.group(1)
            ref = unquote(match.group(3))
            if repo not in REPOS or ref not in BRANCH_REFS:
                continue
            target = unquote(match.group(4)).lstrip("/")
            key = (repo, ref)
            if key not in trees:
                try:
                    trees[key] = fetch_tree(repo, ref, token)
                except (urllib.error.URLError, urllib.error.HTTPError, RuntimeError, ValueError) as exc:
                    print(f"ERROR: cannot fetch tree for {repo}@{ref}: {exc}", file=sys.stderr)
                    return 2
            files, dirs = trees[key]
            checked += 1
            if target not in files and target not in dirs:
                dead.append((str(path.relative_to(root)), lineno, dest))

    print(
        f"Checked {checked} GitHub repo links in {file_count} docs files "
        f"across {len(trees)} repo trees: {len(dead)} dead link(s)."
    )
    for rel, lineno, dest in dead:
        print(f"  {rel}:{lineno}: {dest}")
    return 1 if dead else 0


if __name__ == "__main__":
    sys.exit(main())
