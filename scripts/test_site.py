"""Regression checks for metadata in the combined Pages artifact."""

import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
NS = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}


class SiteDates(unittest.TestCase):
    site = None
    def test_missing_history_does_not_invent_dates(self):
        spec = spec_from_file_location("page_dates", ROOT / "hooks/page_dates.py")
        hook = module_from_spec(spec)
        spec.loader.exec_module(hook)
        page = SimpleNamespace(meta={})
        hook.on_page_content("", page, SimpleNamespace(extra={"dates_git_root": None}))
        self.assertIsNone(page.meta["site_date_published"])
        self.assertIsNone(page.meta["site_date_modified"])

    def test_sitemaps_match_article_metadata_and_file_history(self):
        if self.site is None:
            self.skipTest("Pass a built site directory to run artifact checks")
        for lang, site in (("zh", self.site), ("en", self.site / "en")):
            with self.subTest(lang=lang):
                xml = (site / "sitemap.xml").read_bytes()
                self.assertEqual(gzip.decompress((site / "sitemap.xml.gz").read_bytes()), xml)
                entries = ElementTree.fromstring(xml).findall("s:url", NS)
                articles = {}
                for path in site.glob("era*/*/index.html"):
                    for data in re.findall(r'<script type="application/ld\+json">(.*?)</script>', path.read_text(encoding="utf-8"), re.S):
                        schema = json.loads(data)
                        if schema["@type"] == "ScholarlyArticle":
                            articles[schema["url"]] = schema
                self.assertTrue(articles)
                self.assertTrue(articles.keys() <= {e.findtext("s:loc", namespaces=NS) for e in entries})
                for entry in entries:
                    url = entry.findtext("s:loc", namespaces=NS)
                    if url in articles:
                        self.assertEqual(entry.findtext("s:lastmod", namespaces=NS), articles[url].get("dateModified"), url)
                source = f"docs_{lang}/era3_attention/2017_transformer.md"
                expected = subprocess.check_output(
                    ["git", "-C", str(ROOT), "log", "-1", "--format=%cs", "HEAD", "--", source], text=True,
                ).strip()
                self.assertTrue(expected, "This test requires Git history")
                transformer = next(schema for url, schema in articles.items() if url.endswith("/2017_transformer/"))
                self.assertEqual(transformer["dateModified"], expected)
                self.assertNotIn("datePublished", transformer)


if __name__ == "__main__":
    SiteDates.site = Path(sys.argv.pop(1)).resolve()
    unittest.main()
