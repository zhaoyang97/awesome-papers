#!/usr/bin/env python3
"""Submit awesome.papernotes.org URLs (ZH + EN) to Bing IndexNow."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote

HOST = "awesome.papernotes.org"
INDEXNOW_ENDPOINT = "https://api.indexnow.org/indexnow"
ROOT = Path(__file__).resolve().parents[1]
RETRY_DELAYS = (15, 30, 60)


def _md_to_url(rel_path: str) -> str | None:
    if rel_path.startswith("docs_zh/"):
        sub = rel_path[len("docs_zh/"):]
        prefix = f"https://{HOST}/"
    elif rel_path.startswith("docs_en/"):
        sub = rel_path[len("docs_en/"):]
        prefix = f"https://{HOST}/en/"
    else:
        return None
    if not sub.endswith(".md") or any(part.startswith(".") for part in sub.split("/")):
        return None
    sub = quote(sub)
    if sub == "index.md":
        return prefix
    if sub.endswith("/index.md"):
        return prefix + sub[:-len("index.md")]
    return prefix + sub[:-3] + "/"


def _all_pages():
    for base in ("docs_zh", "docs_en"):
        for path in (ROOT / base).rglob("*.md"):
            if path.is_file():
                yield path.relative_to(ROOT).as_posix()


def _changes_site_output(path):
    return path.startswith(("hooks/", "overrides/")) or path in {
        "mkdocs_zh.yml", "mkdocs_en.yml", "requirements-site.txt", ".github/workflows/deploy.yml"
    }


def collect_urls(base=None):
    if base is None:
        print("IndexNow scope: all current pages (no deployment base)")
        changes = []
        pages = _all_pages()
    else:
        # Include removals and both ends of renames so Bing can refresh old URLs.
        changes = subprocess.check_output(
            ["git", "-C", str(ROOT), "diff", "--name-only", "--no-renames", "-z", base, "HEAD", "--"],
            text=True,
        ).split("\0")
        if any(_changes_site_output(path) for path in changes):
            print("IndexNow scope: all current pages (build inputs changed), plus changed URLs")
            pages = _all_pages()
        else:
            print("IndexNow scope: URLs changed since the previous successful submission")
            pages = ()
    urls = {u for path in changes if (u := _md_to_url(path))}
    urls.update(u for path in pages if (u := _md_to_url(path)))
    return sorted(urls)


def submit_indexnow(urls: list[str], key: str, dry_run: bool) -> int:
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
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                print(f"IndexNow submitted {len(urls)} URLs -> HTTP {resp.status}")
                return 0
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            exc.close()
            try:
                details = json.loads(body)
            except ValueError:
                details = None
            pending = (exc.code == 403 and isinstance(details, dict)
                       and details.get("errorCode") == "SiteVerificationNotCompleted")
            if not pending or attempt == len(RETRY_DELAYS):
                print(f"IndexNow HTTP {exc.code}: {body}", file=sys.stderr)
                return 1
            delay = RETRY_DELAYS[attempt]
            print(f"IndexNow verification pending; retrying in {delay}s", flush=True)
            time.sleep(delay)
        except urllib.error.URLError as exc:
            print(f"IndexNow request failed: {exc.reason}", file=sys.stderr)
            return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", required=True)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--base", help="SHA or revision of the previous successful submission")
    scope.add_argument("--changed-only", action="store_true", help="Compare HEAD with its parent")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    urls = collect_urls("HEAD~1" if args.changed_only else args.base)
    return submit_indexnow(urls, args.key, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
