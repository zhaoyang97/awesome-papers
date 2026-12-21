#!/usr/bin/env python3
"""Validate search titles and internal links in the combined Pages artifact."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.in_title = False
        self.title = ""
        self.links = set()
        self.anchors = set()
        self.canonical = None
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if anchor := attrs.get("id") or (attrs.get("name") if tag == "a" else None):
            self.anchors.add(anchor)
        if tag == "title":
            self.in_title = True
        if tag == "link" and attrs.get("rel") == "canonical":
            self.canonical = attrs.get("href")
        if tag == "a" or tag == "link" and attrs.get("rel") in {"alternate", "canonical"}:
            if url := attrs.get("href"):
                self.links.add(url)

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title:
            self.title += data


def page_url(path, root, origin):
    relative = path.relative_to(root).as_posix()
    if path.name == "index.html":
        relative = relative[:-len("index.html")]
    return origin + "/" + quote(relative)


def check(root):
    if not (root / "index.html").is_file() or not (root / "en/index.html").is_file():
        return ["Expected Chinese and English builds in SITE_DIR and SITE_DIR/en"], 0

    origin = "https://awesome.papernotes.org"
    host = urlsplit(origin).netloc
    pages = {path: Page(path) for path in root.rglob("*.html") if path.name != "404.html"}
    errors = []
    titles = {}
    for source, page in sorted(pages.items()):
        url = page_url(source, root, origin)
        label = source.relative_to(root).as_posix()
        if page.canonical != url:
            errors.append(f"{label}: expected canonical {url}, got {page.canonical!r}")
        title = " ".join(page.title.split())
        max_title = 92 if label.startswith("en/") else 70
        if not title or len(title) > max_title:
            errors.append(f"{label}: title must be 1–{max_title} characters ({len(title)}): {title!r}")
        if previous := titles.get(title.casefold()):
            errors.append(f"{label}: duplicate title {title!r} also used by {previous}")
        titles[title.casefold()] = label

        for link in sorted(page.links):
            target_url = urlsplit(urljoin(url, link))
            if target_url.scheme not in {"http", "https"} or target_url.netloc.lower() != host:
                continue
            target = root / unquote(target_url.path).lstrip("/")
            if target.is_dir():
                target /= "index.html"
            if not target.is_file():
                errors.append(f"{label}: missing internal target {link!r}")
            elif target_url.fragment and target in pages:
                fragment = unquote(target_url.fragment).partition(":~:")[0]
                if fragment and fragment not in pages[target].anchors:
                    errors.append(f"{label}: missing anchor in {link!r}")
    return errors, len(pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site_dir", type=Path)
    args = parser.parse_args()
    errors, count = check(args.site_dir.resolve())
    for error in errors:
        print(error)
    print(f"Checked {count} pages: {len(errors)} errors")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
