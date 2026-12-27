"""Write a copy of the page that works without Python into site/, for GitHub Pages.   Run: python build_site.py"""
import shutil

import sentiment as sa
from app import app, page

SITE = sa.ROOT / "site"

if __name__ == "__main__":
    shutil.rmtree(SITE, ignore_errors=True)
    shutil.copytree(sa.ROOT / "static", SITE / "static")
    with app.test_request_context():
        (SITE / "index.html").write_text(page(online=True), encoding="utf-8")
    (SITE / ".nojekyll").touch()  # tells GitHub to serve the files as they are
    print(f"Wrote {SITE}")
