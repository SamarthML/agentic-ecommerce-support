"""The two pages: served safely, and written so that text can never become HTML."""

import re
from pathlib import Path

import pytest

from app.main import STATIC_DIR
from tests.test_api import Site, site  # noqa: F401  (site is a fixture)

# Everything in JavaScript that can turn text into HTML or code.
DANGEROUS = re.compile(
    r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|createContextualFragment|DOMParser"
    r"|srcdoc|setHTMLUnsafe|\beval\b|new Function|javascript:|setAttribute"
)


@pytest.mark.parametrize("path", sorted(STATIC_DIR.glob("*.js")), ids=lambda path: path.name)
def test_scripts_only_insert_text(path: Path) -> None:
    assert not DANGEROUS.search(path.read_text("utf-8"))


@pytest.mark.parametrize("path", sorted(STATIC_DIR.glob("*.html")), ids=lambda path: path.name)
def test_pages_have_no_inline_code_and_say_demo(path: Path) -> None:
    html = path.read_text("utf-8")
    assert "Demo with synthetic data" in html
    assert not re.search(r"\son\w+=|style=|<script(?![^>]*src=)|https?://", html)


@pytest.mark.parametrize(("path", "content_type"), [
    ("/", "text/html"), ("/admin", "text/html"), ("/static/style.css", "text/css"),
    ("/static/chat.js", "text/javascript"), ("/static/common.js", "text/javascript"),
    ("/static/approvals.js", "text/javascript"),
])
def test_files_are_served_with_the_right_type(site: Site, path: str, content_type: str) -> None:  # noqa: F811
    response = site.client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(content_type)
    assert "default-src 'none'" in response.headers["content-security-policy"]


def test_files_outside_the_static_folder_are_not_served(site: Site) -> None:  # noqa: F811
    for path in ("/static/../main.py", "/static/%2e%2e/main.py", "/static/..%5cmain.py", "/.env"):
        assert site.client.get(path).status_code == 404
