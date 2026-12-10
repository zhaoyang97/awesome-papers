#!/usr/bin/env python3
"""Submit awesome.papernotes.org URLs (ZH + EN) to Bing IndexNow."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import List

HOST = "awesome.papernotes.org"
INDEXNOW_ENDPOINT = "https://api.indexnow.org/indexnow"
ROOT = Path(__file__).resolve().parents[1]


def _md_to_url(rel_path: str) -> str | None:
    if rel_path.startswith("docs_zh/"):
        sub = rel_path[len("docs_zh/"):]
        prefix = f"https://{HOST}/"
    elif rel_path.startswith("docs_en/"):
        sub = rel_path[len("docs_en/"):]
        prefix = f"https://{HOST}/en/"
    else:
        return None
    if not sub.endswith(".md"):
        return None
    if sub == "index.md":
        return prefix
    if sub.endswith("/index.md"):
        return prefix + sub[:-len("index.md")]
    return prefix + sub[:-3] + "/"


def collect_urls(changed_only: bool) -> List[str]:
    urls = set()
    if changed_only:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "diff", "--name-only", "--diff-filter=AM", "HEAD~1", "HEAD"],
            text=True,
        )
        for line in out.splitlines():
            u = _md_to_url(line.strip())
            if u:
                urls.add(u)
    else:
        for base in ("docs_zh", "docs_en"):
            for path in (ROOT / base).rglob("*.md"):
                rel = path.relative_to(ROOT).as_posix()
                u = _md_to_url(rel)
                if u:
                    urls.add(u)
    # Always include bilingual homepages when submitting
    if urls or not changed_only:
        urls.add(f"https://{HOST}/")
        urls.add(f"https://{HOST}/en/")
    return sorted(urls)


def submit_indexnow(urls: List[str], key: str, dry_run: bool) -> int:
    if not urls:
        print("No URLs to submit.")
        return 0
    payload = {
        "host": HOST,
        "key": key,
        "keyLocation": f"https://{HOST}/{key}.txt",
        "urlList": urls,
    }
    if dry_run:
        print(f"[DRY-RUN] Would submit {len(urls)} URLs to IndexNow (first 5): {urls[:5]}")
        return 0
    req = urllib.request.Request(
        INDEXNOW_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            print(f"IndexNow submitted {len(urls)} URLs -> HTTP {resp.status}")
            return 0
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "ignore")
        print(f"IndexNow HTTP {exc.code}: {body}", file=sys.stderr)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", required=True)
    parser.add_argument("--changed-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    urls = collect_urls(args.changed_only)
    return submit_indexnow(urls, args.key, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
