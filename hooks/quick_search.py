"""Generate one small paper catalog per language and share the UI assets."""

import json
from pathlib import Path
import re

from mkdocs.structure.files import File


def on_files(files, config, **kwargs):
    assets = Path(__file__).with_name("assets")
    for name in ("quick-search.js", "quick-search.css"):
        files.append(File.generated(config, f"assets/{name}", abs_src_path=str(assets / name)))


def search_row(page):
    slug = page.file.name.split("_", 1)[1].replace("_", " ")
    title = page.meta.get("seo_title", page.title).removesuffix("｜论文解读").removesuffix(" | Paper Deep Dive")
    short = re.split(r"\s+[—–-]\s+|[:：]", title, maxsplit=1)[0]
    extra = page.meta.get("search_aliases") or []
    if isinstance(extra, str):
        extra = [extra]
    return [page.url, title, list(dict.fromkeys((short, slug, *extra))),
            page.meta.get("title", title), page.meta.get("description", "")]


def on_env(env, config, files, **kwargs):
    # Page content hooks have populated metadata; static files are copied next.
    rows = [search_row(file.page) for file in files.documentation_pages()
            if file.page and re.fullmatch(r"era[^/]+/\d{4}_[^/]+\.md", file.src_uri)]
    files.append(File.generated(config, "assets/quick-search.json",
                                content=json.dumps(rows, ensure_ascii=False, separators=(",", ":"))))
