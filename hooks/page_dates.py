"""Set page dates from explicit metadata or complete Git history."""

import subprocess
from datetime import date
from pathlib import Path


def iso_date(value):
    try:
        return date.fromisoformat(str(value)).isoformat()
    except ValueError:
        return None


def git_output(directory, *args):
    result = subprocess.run(
        ["git", "-C", str(directory), *args], capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def on_config(config, **kwargs):
    docs = Path(config.docs_dir)
    try:
        repo = git_output(docs, "rev-parse", "--show-toplevel")
        if not repo or git_output(docs, "rev-parse", "--is-shallow-repository") != "false":
            repo = None
    except FileNotFoundError:
        repo = None
    config.extra["dates_git_root"] = repo


def on_page_content(html, page, config, **kwargs):
    published = iso_date(page.meta.get("date_published") or page.meta.get("date"))
    modified = iso_date(page.meta.get("date_modified"))
    if not modified and (repo := config.extra["dates_git_root"]):
        source = Path(page.file.abs_src_path).relative_to(repo).as_posix()
        modified = iso_date(git_output(repo, "log", "-1", "--format=%cs", "HEAD", "--", source))
    if published and modified and modified < published:
        modified = None
    page.meta["site_date_published"] = published
    page.meta["site_date_modified"] = modified
