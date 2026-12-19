"""Derive search titles and descriptions without editing notes."""

import re
from html import unescape
from html.parser import HTMLParser


# In this summary the removed formula is part of the sentence's grammar.
DESCRIPTION_OVERRIDES = {
    "era3_attention/2017_transformer.md": {
        "zh": "Transformer 用自注意力取代循环网络，使序列训练可以并行。本文解释多头注意力与位置编码如何协作，以及这套架构为何成为 BERT、GPT 和 ViT 的基础。",
        "en": "How the Transformer replaced recurrence with self-attention, made sequence training parallel, and laid the groundwork for BERT, GPT, and ViT.",
    },
}


class SummaryParser(HTMLParser):
    def __init__(self, heading):
        super().__init__()
        self.heading = heading
        self.in_heading = False
        self.in_paragraph = False
        self.in_summary = False
        self.done = False
        self.hidden = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if self.done:
            return
        if tag == "h2":
            if self.in_summary:
                self.done = True
                return
            self.in_heading = True
            self.parts.clear()
        elif tag == "p" and self.in_summary:
            self.in_paragraph = True
        if self.hidden or set(dict(attrs).get("class", "").split()) & {
            "arithmatex", "headerlink", "footnote-ref"
        }:
            if tag not in {"br", "img", "hr", "wbr", "input"}:
                self.hidden.append(tag)

    def handle_endtag(self, tag):
        if self.hidden and tag == self.hidden[-1]:
            self.hidden.pop()
        elif not self.done and tag == "h2" and self.in_heading:
            self.in_heading = False
            self.in_summary = "".join(self.parts).strip() == self.heading
            self.parts.clear()
        elif tag == "p" and self.in_paragraph:
            self.in_paragraph = False
            self.done = bool("".join(self.parts).strip())

    def handle_data(self, data):
        if not self.done and not self.hidden and (self.in_heading or self.in_paragraph):
            self.parts.append(data)


def excerpt(text, limit, *, words=False):
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r" +([，。；：！？,.!?;:)）])", r"\1", text)
    if len(text) <= limit:
        return text
    # Prefer a sentence boundary; otherwise truncate at a word for English.
    sent_re = r"[。！？]|[.!?](?= |$)"
    end = max((m.end() for m in re.finditer(sent_re, text[:limit])), default=0)
    if end >= limit * 0.6:
        return text[:end]
    # Look slightly past limit to finish a sentence cleanly when close to boundary.
    ext_limit = int(limit * 1.35)
    first_after = next((m.end() for m in re.finditer(sent_re, text[:ext_limit]) if m.end() >= limit * 0.6), 0)
    if first_after:
        return text[:first_after]
    clipped = text[:limit - 1].rstrip()
    if words and " " in clipped and text[limit - 1].isalnum() and clipped[-1].isalnum():
        clipped = clipped.rsplit(" ", 1)[0]
    return clipped.rstrip(" ,;:，；：、—") + "…"


def search_title(html, page, chinese):
    if page.meta.get("seo_title"):
        return page.meta["seo_title"]
    # The rendered heading is the editorial title; frontmatter often holds
    # the formal paper title, which can be identical in both languages.
    h1 = re.search(r"<h1(?:\s[^>]*)?>(.*?)</h1>", html, re.DOTALL)
    title = unescape(re.sub(r"<[^>]+>", "", h1.group(1))).removesuffix("¶").strip() if h1 else page.title
    suffix = "｜论文解读" if chinese else " | Paper Deep Dive"
    limit = (70 if chinese else 92) - len(suffix)
    if len(title) > limit:
        short = re.split(r"\s+[—–-]\s+|[：:]\s+|：", title, maxsplit=1)[0]
        min_short = 12 if chinese else 28
        if short != title and min_short <= len(short) <= limit:
            title = short
        else:
            title = excerpt(title, limit, words=not chinese)
    return title + suffix


def on_page_content(html, page, config, **kwargs):
    if page.is_homepage:
        return
    language = config.theme.get("language")
    source = page.file.src_uri
    chinese = language == "zh"
    is_index = source.endswith("/index.md")
    page.meta["seo_title"] = search_title(html, page, chinese)
    if page.meta.get("description"):
        return
    override = DESCRIPTION_OVERRIDES.get(source, {}).get(language)
    if override:
        page.meta["description"] = override
        return
    parser = SummaryParser("一句话总结" if chinese else "TL;DR")
    if is_index:
        # Era indexes place their editorial introduction before the notes list.
        parser.in_summary = True
    parser.feed(html)
    description = excerpt("".join(parser.parts), 115 if chinese else 160, words=not chinese)
    if description:
        page.meta["description"] = description
