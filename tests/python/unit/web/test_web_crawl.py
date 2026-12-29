"""COMPASS web crawling tests"""

import json
import asyncio
import logging
import types
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from bs4 import BeautifulSoup
from crawl4ai.models import Link as TestLink
from elm.web.document import PDFDocument

from compass.utilities.event_log import EventLog, use_event_log
from compass.scripts import download
from compass.web import website_crawl
from compass.utilities.url import (
    URLPartFilter,
    normalize_domain,
    sanitize_url,
    base_website_url,
)
from compass.web.website_crawl import (
    COMPASSCrawler,
    COMPASSLinkScorer,
    DOC_THRESHOLD,
    _DEPTH_KEY,
    _SCORE_KEY,
    _Link,
    _PageVisit,
    _debug_info_on_links,
    _default_found_enough_docs,
    _extract_links_from_html,
    _locator_text,
    _collect_click_results,
)


class StubLocator:
    """Simple locator stub that mimics Playwright locator behavior"""

    def __init__(self, *, visible=True, enabled=True, content=None, exc=None):
        self.visible = visible
        self.enabled = enabled
        self.content = content
        self.exc = exc
        self.page = None
        self.clicks = 0

    async def is_visible(self):
        return self.visible

    async def is_enabled(self):
        return self.enabled

    async def click(self, timeout=10_000):
        self.clicks += 1
        if self.exc:
            raise self.exc
        if self.content is not None and self.page is not None:
            self.page.html = self.content

    async def hover(self, timeout=10_000):
        self.page.html = self.content


class StubLocators:
    """Container for Playwright locator collections"""

    def __init__(self, page, locators):
        self._page = page
        self._locators = list(locators)

    async def count(self):
        return len(self._locators)

    def nth(self, index):
        locator = self._locators[index]
        locator.page = self._page
        return locator


class StubPage:
    """Stub Playwright page for deterministic content capture"""

    def __init__(self, html, locator_map=None):
        self.html = html
        self._locator_map = locator_map or {}
        self.visited = []
        self.waits = []
        self.url = "about:blank"

    async def goto(self, url, *, wait_until):
        self.url = url
        self.visited.append((url, wait_until))

    async def wait_for_timeout(self, timeout):
        self.waits.append(timeout)

    async def content(self):
        return self.html

    def locator(self, selector):
        locators = [
            locator
            for html, matches in self._locator_map.items()
            if BeautifulSoup(html, "html.parser").select_one(selector)
            for locator in matches
        ]
        return StubLocators(self, locators)


@pytest.mark.parametrize(
    "url, expected_out",
    [
        (
            "https://prattvilleal.gov/venue/autauga-county-commission/",
            "https://prattvilleal.gov/",
        ),
        (
            "https://cityofbayminetteal.gov/government/city-council?x=1",
            "https://cityofbayminetteal.gov/",
        ),
        ("not-a-url", "not-a-url"),
    ],
)
def test_base_website_url(url, expected_out):
    """Collapse website URLs to their root domain"""

    assert base_website_url(url) == expected_out


@pytest.fixture
# ruff: ignore[complex-structure]
def crawler_setup(monkeypatch):
    """Provide a COMPASS crawler with deterministic dependencies"""

    class DummyPDFDocument:
        def __init__(self, text, attrs=None):
            self.text = text
            self.attrs = {"doc_type": "pdf"}
            self.attrs.update(attrs or {})
            self.source = self.attrs.get("source", "pdf")

    class DummyHTMLDocument:
        def __init__(self, parts, attrs=None):
            self.parts = list(parts)
            self.text = "\n".join(parts)
            self.attrs = attrs or {}
            self.source = self.attrs.get("source", "html")

    loader_docs = {}

    class DummyLoader:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.loader_docs = loader_docs
            self.fetch_calls = []

        async def fetch(self, url):
            self.fetch_calls.append(url)
            entry = self.loader_docs.get(url)
            if isinstance(entry, Exception):
                raise entry
            if entry is not None:
                return entry
            return DummyHTMLDocument(
                [f"<html>{url}</html>"], attrs={"source": url}
            )

    monkeypatch.setattr(website_crawl, "HTMLDocument", DummyHTMLDocument)
    monkeypatch.setattr(website_crawl, "_PDFOnlyLoader", DummyLoader)
    monkeypatch.setattr(website_crawl, "COMPASSWebFileLoader", DummyLoader)

    async def no_redirect(url, **_kwargs):  # ruff: ignore[unused-async]
        return url

    monkeypatch.setattr(website_crawl, "get_redirected_url", no_redirect)

    async def validator(doc):
        await asyncio.sleep(0)
        return "keep" in getattr(doc, "text", "")

    async def scorer(links):
        await asyncio.sleep(0)
        for idx, info in enumerate(links):
            info["score"] = 100 - idx
        return links

    crawler = COMPASSCrawler(
        validator=validator,
        url_scorer=scorer,
        num_link_scores_to_check_per_page=1,
        max_pages=4,
    )
    return {
        "crawler": crawler,
        "loader_docs": loader_docs,
        "pdf_cls": DummyPDFDocument,
        "html_cls": DummyHTMLDocument,
    }


@pytest.fixture(scope="module")
def compass_logger():
    """Provide compass logger with DEBUG_TO_FILE level for tests"""
    logger = logging.getLogger("compass")
    prev_level = logger.level
    logger.setLevel("DEBUG_TO_FILE")
    try:
        yield logger
    finally:
        logger.setLevel(prev_level)


def test_link_equality():
    """Test equality of Link instances"""

    assert _Link() == _Link()
    assert _Link() == _Link(title="test")
    assert _Link() == _Link(text="test")
    assert _Link() == _Link(base_domain="test")
    assert _Link() != _Link(href="test")

    link1 = TestLink(title="test", href="http://example.com/test")
    link2 = _Link(title="Test", href="http://example.com/test")

    assert link1 == link2
    assert link2 == "http://example.com/test"

    assert link2 != "http://example.com/test2"

    assert link2 in {"http://example.com/test", "http://example.com/test2"}
    assert link2 not in {
        "http://example.com/test2",
        "http://example.com/test3",
    }

    assert link2 == "http://example.com/test"


def test_link_consistent_domain():
    """Test `Link.consistent_domain` property"""

    assert _Link().consistent_domain
    assert not _Link(base_domain="example.com").consistent_domain
    assert _Link(
        href="example.com/test", base_domain="example.com"
    ).consistent_domain
    assert _Link(
        href="https://example.com/test",
        base_domain="http://www.example.com/",
    ).consistent_domain
    assert _Link(
        href="https://planning.example.com/test",
        base_domain="https://example.com/",
    ).consistent_domain
    assert not _Link(
        href="https://example.com.evil.test/",
        base_domain="https://example.com/",
    ).consistent_domain


def test_link_resembles_pdf():
    """Test `Link.resembles_pdf` property"""

    assert not _Link().resembles_pdf
    assert _Link(title="example.pdf").resembles_pdf
    assert _Link(href="example.pdf").resembles_pdf
    assert not _Link(base_domain="example.pdf").resembles_pdf


def test_link_hash_and_repr():
    """Ensure hash, repr, and str outputs are informative"""

    link = _Link(
        title="Example",
        href="https://example.com/path",
        base_domain="https://example.com",
    )
    assert isinstance(hash(link), int)
    assert "Example" in repr(link)
    assert "https://example.com/path" in str(link)


def test_compass_link_scorer_assign_value():
    """Validate keyword scoring logic unique to COMPASS scorer"""

    scorer = object.__new__(COMPASSLinkScorer)
    scorer.keyword_points = {"solar": 3, "energy": 5}

    assert scorer._assign_value("Solar energy plant") == 8
    assert scorer._assign_value("Hydro only") == 0


def test_sanitize_url_handles_spaces_and_queries():
    """Verify URL sanitization for paths and query strings"""

    sanitized = sanitize_url("https://example.com/some path/?foo=bar baz")
    assert " " not in sanitized
    assert "%20" in sanitized


def test_sanitize_url_preserves_existing_percent_encoding():
    """Already-escaped path segments should not be escaped again"""

    sanitized = sanitize_url(
        "https://example.com/vertical/sites/%7Babc-123%7D/file.pdf"
    )
    assert "%7Babc-123%7D" in sanitized
    assert "%257B" not in sanitized


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("codelibrary.amlegal.com", "codelibrary.amlegal.com"),
        (
            "www.codelibrary.amlegal.com",
            "codelibrary.amlegal.com",
        ),
        (
            "https://www.codelibrary.amlegal.com/codes/example",
            "codelibrary.amlegal.com",
        ),
    ],
)
def test_normalize_domain_handles_bare_hostnames(url, expected):
    """Bare hostnames should normalize the same as full URLs"""

    assert normalize_domain(url) == expected


def test_extract_links_from_html_filters_blacklist():
    """Ensure blacklist filtering removes social links"""

    html = """
    <a href="/keep">Keep Link</a>
    <a href="https://facebook.com/page">Facebook</a>
    <a href="https://example.com/ok.pdf">PDF Title</a>
    """
    links = _extract_links_from_html(html, base_url="https://example.com")
    test_refs = {link.href for link in links}

    assert "https://example.com/keep" in test_refs
    assert all("facebook" not in link.href for link in links)
    assert "https://example.com/ok.pdf" in test_refs


def test_extract_links_from_html_applies_shared_url_filters():
    """Custom URL parts should filter links with whitelist precedence"""
    html = """
    <a href="/BLOCKED/drop.pdf">Blocked</a>
    <a href="/blocked/keep.pdf">Whitelisted</a>
    <a href="/events-allowed">Events</a>
    """
    url_filter = URLPartFilter(
        [*website_crawl._BLACKLIST_SUBSTRINGS, "blocked"],
        ["blocked/keep", "events-allowed"],
    )

    links = _extract_links_from_html(
        html, base_url="https://example.com", url_filter=url_filter
    )
    test_refs = {link.href for link in links}

    assert "https://example.com/BLOCKED/drop.pdf" not in test_refs
    assert "https://example.com/blocked/keep.pdf" in test_refs
    assert "https://example.com/events-allowed" in test_refs


def test_url_part_filter_blacklist_match_returns_first_match():
    """Return the first matching term in blacklist order"""
    url_filter = URLPartFilter(["second", "first"])

    match = url_filter.blacklist_match(
        "https://example.com/first/second/document.pdf"
    )

    assert match == "second"


def test_url_part_filter_whitelist_overrides_blacklist():
    """Whitelist matches should override blacklist matches"""
    url_filter = URLPartFilter(["blocked"], ["blocked/allowed"])

    match = url_filter.blacklist_match(
        "https://example.com/blocked/allowed/document.pdf"
    )

    assert match is None


def test_url_part_filter_returns_non_whitelisted_blacklist_match():
    """Return later blacklist matches not covered by the whitelist"""
    url_filter = URLPartFilter(["first", "second"], ["first/allowed"])

    match = url_filter.blacklist_match(
        "https://example.com/first/allowed/second/document.pdf"
    )

    assert match is None


def test_extract_links_from_html_sets_title_from_anchor():
    """Anchor text should populate link title"""

    html = """
    <a href="/doc.pdf">Permit Standards</a>
    """
    links = _extract_links_from_html(html, base_url="https://example.com")
    assert len(links) == 1
    link = next(iter(links))
    assert link.title == "Permit Standards"


@pytest.mark.asyncio
async def test_compass_link_scorer_scores_anchor_text():
    """COMPASSLinkScorer must score anchor text via the 'text' key"""

    scorer = COMPASSLinkScorer(keyword_points={"permit": 10, "pdf": 3})
    links = [
        {
            "text": "Permit Standards",
            "href": "https://example.com/doc.pdf",
            "title": "Permit Standards",
        },
        {"text": "", "href": "https://example.com/index.html", "title": ""},
    ]
    scored = await scorer.score(links)
    assert scored[0]["score"] == 13
    assert scored[1]["score"] == 0


def test_debug_info_on_links_logs_expected(
    compass_logger, assert_message_was_logged
):
    """Check debug logging for link collections"""

    _debug_info_on_links([])
    assert_message_was_logged(
        "Found no links", log_level="DEBUG", clear_records=True
    )

    links = [
        {"score": idx, "title": f"Doc {idx}", "href": f"https://e/{idx}"}
        for idx in range(5)
    ]
    _debug_info_on_links(links)
    assert_message_was_logged("Found 5 links", log_level="DEBUG")
    assert_message_was_logged("Doc 0", log_level="DEBUG")


@pytest.mark.asyncio
async def test_default_found_enough_docs_threshold():
    """Validate default termination threshold logic"""

    docs = [None] * DOC_THRESHOLD
    assert await _default_found_enough_docs(docs)
    assert not await _default_found_enough_docs(docs[:-1])


@pytest.mark.asyncio
async def test_get_locator_text_returns_none_when_not_visible():
    """Locator text fetch skips invisible elements"""

    page = StubPage("<html></html>")
    locators = StubLocators(page, [StubLocator(visible=False)])
    assert await _locator_text(locators, 0, page) is None


@pytest.mark.asyncio
async def test_get_locator_text_returns_none_when_not_enabled():
    """Locator text fetch skips disabled elements"""

    page = StubPage("<html></html>")
    locators = StubLocators(page, [StubLocator(enabled=False)])
    assert await _locator_text(locators, 0, page) is None


@pytest.mark.asyncio
async def test_get_locator_text_returns_content_on_click():
    """Locator text fetch returns updated page content post-click"""

    updated_html = "<html>clicked</html>"
    page = StubPage("<html>original</html>")
    locators = StubLocators(page, [StubLocator(content=updated_html)])
    assert await _locator_text(locators, 0, page) == updated_html


@pytest.mark.asyncio
async def test_collect_click_results_collects_text():
    """Collect text produced by clicking configured selectors"""

    updated_html = "<html>after</html>"
    page = StubPage(
        "<html>before</html>",
        locator_map={
            "<button></button>": [StubLocator(content=updated_html)],
        },
    )
    assert await _collect_click_results(page) == [updated_html]


@pytest.mark.asyncio
async def test_collect_click_results_ignores_errors():
    """Ensure Playwright errors are swallowed during locator walks"""

    page = StubPage(
        "<html>start</html>",
        locator_map={
            "<button></button>": [
                StubLocator(
                    exc=website_crawl.PlaywrightError("error"),
                )
            ]
        },
    )
    assert await _collect_click_results(page) == []


@pytest.mark.asyncio
async def test_reset_crawl_sanitizes_and_initializes(crawler_setup):
    """Resetting the crawler should clear state and sanitize URLs"""

    crawler = crawler_setup["crawler"]
    base_url, start_link = await crawler._reset_crawl(
        "https://example.com/path with space/"
    )
    assert " " not in base_url
    assert start_link.href.startswith("https://example.com")
    assert crawler._out_docs == []
    assert crawler._already_visited == {}


@pytest.mark.asyncio
async def test_blacklisted_landing_url_does_not_count_as_visited(
    crawler_setup,
):
    """A blacklisted landing URL should consume no crawl capacity"""
    crawler = crawler_setup["crawler"]
    crawler.url_filter = URLPartFilter(["blocked.example"])
    visit_hook_urls = []

    async def visit_hook(link):
        await asyncio.sleep(0)
        visit_hook_urls.append(link.href)

    docs = await crawler.run(
        "https://blocked.example",
        crawl_timeout_s=10,
        on_new_page_visit_hook=visit_hook,
    )

    assert docs == []
    assert crawler._already_visited == {}
    assert visit_hook_urls == []


@pytest.mark.asyncio
async def test_website_link_is_doc_skips_pre_checked(crawler_setup):
    """Links flagged as previously checked are skipped"""

    crawler = crawler_setup["crawler"]
    link = _Link(
        title="Checked",
        href="https://example.com/page",
        base_domain="https://example.com",
    )
    crawler.checked_previously.add(link)
    assert not await crawler._website_link_is_doc(link, 0, 0)


@pytest.mark.asyncio
async def test_website_link_is_doc_same_domain_non_pdf_returns_false(
    crawler_setup, monkeypatch
):
    """Same-domain HTML pages must stay on the recursive crawl path"""

    crawler = crawler_setup["crawler"]
    link = _Link(
        title="Internal",
        href="https://example.com/page",
        base_domain="https://example.com",
    )
    html_doc_calls = 0

    async def fake_is_pdf(_link, _depth, _score):  # ruff:ignore[unused-async]
        return False

    async def fake_as_html_doc(_link, _depth, _score):  # ruff:ignore[unused-async]
        nonlocal html_doc_calls
        html_doc_calls += 1
        return True

    monkeypatch.setattr(crawler, "_website_link_is_pdf", fake_is_pdf)
    monkeypatch.setattr(crawler, "_website_link_as_html_doc", fake_as_html_doc)

    assert not await crawler._website_link_is_doc(link, 0, 0)
    assert html_doc_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "domain",
    [
        "ecode360.com",
        "codelibrary.amlegal.com",
        "city.library.municode.com",
        "www.codepublishing.com",
        "dsireusa.org",
        "windaction.org",
    ],
)
async def test_crawl_checks_legal_library_html(crawler_setup, mocker, domain):
    """Validate library pages once, including HTML at the depth limit"""
    crawler = crawler_setup["crawler"]
    crawler.max_depth = 2
    root = f"https://{domain}/"
    index = f"{root}index"
    section = f"{root}section"
    pages = {
        root: '<a href="index">Index</a>',
        index: 'keep zoning code <a href="section">Ordinance</a>',
        section: "keep ordinance text",
    }
    render = mocker.patch.object(
        crawler, "_fetch_html", side_effect=lambda url, _depth: pages[url]
    )
    mocker.patch.object(website_crawl.TempFileCache, "call", return_value=None)
    validate = mocker.spy(crawler, "validator")
    for url in (index, section):
        final_doc = crawler_setup["html_cls"]([pages[url]], {"source": url})
        final_doc.empty = False
        crawler.final_afl.loader_docs[url] = final_doc

    docs = await crawler.run(root, crawl_timeout_s=10)

    assert [call.args[0] for call in render.await_args_list] == list(pages)
    assert [call.args[0].text for call in validate.await_args_list] == list(
        pages.values()
    )
    assert crawler.final_afl.fetch_calls == [index, section]
    assert [doc.attrs["source"] for doc in docs] == [index, section]
    assert [doc.attrs[_DEPTH_KEY] for doc in docs] == [1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "https://notecode360.com/",
        "https://codelibrary.amlegal.com.example.org/",
        "https://county.gov/ecode360.com",
    ],
)
async def test_crawl_ignores_legal_library_lookalikes(
    crawler_setup, mocker, url
):
    """Only a matching host makes ordinary navigation HTML a candidate"""
    crawler = crawler_setup["crawler"]
    mocker.patch.object(crawler, "_fetch_html", return_value="keep ordinance")
    acquire = mocker.spy(crawler, "_website_link_as_html_doc")

    assert await crawler.run(url, crawl_timeout_s=10) == []
    acquire.assert_not_awaited()


@pytest.mark.asyncio
async def test_library_crawl_stops_when_landing_page_is_enough(
    crawler_setup, mocker
):
    """An accepted library page can satisfy the crawl before recursion"""
    crawler = crawler_setup["crawler"]
    root = "https://ecode360.com/"
    html = 'keep ordinance <a href="section">Section</a>'
    mocker.patch.object(crawler, "_fetch_html", return_value=html)
    mocker.patch.object(website_crawl.TempFileCache, "call", return_value=None)
    doc = crawler_setup["html_cls"]([html], {"source": root})
    doc.empty = False
    crawler.final_afl.loader_docs[root] = doc

    stop = mocker.AsyncMock(side_effect=bool)
    docs = await crawler.run(
        root, crawl_timeout_s=10, termination_callback=stop
    )

    assert docs == [doc]
    assert crawler.fast_afl.fetch_calls == [root]


@pytest.mark.asyncio
async def test_library_revisit_follows_links_without_rechecking_html(
    crawler_setup, mocker
):
    """A shorter path exposes more links without duplicate validation"""
    crawler = crawler_setup["crawler"]
    crawler.max_depth = 2
    crawler.max_pages = 10
    crawler.num_scores_to_check_per_page = 2
    root = "https://ecode360.com/"
    pages = {
        root: '<a href="index">Index</a><a href="code">Code</a>',
        f"{root}index": '<a href="code">Code</a>',
        f"{root}code": '<a href="section">Section</a>',
        f"{root}section": "Ordinance",
    }
    crawler.url_scorer = COMPASSLinkScorer(
        {"index": 10, "code": 5, "section": 1}
    ).score
    mocker.patch.object(
        crawler, "_fetch_html", side_effect=lambda url, _depth: pages[url]
    )
    mocker.patch.object(website_crawl.TempFileCache, "call", return_value=None)
    validate = mocker.spy(crawler, "validator")

    docs = await crawler.run(root, crawl_timeout_s=10, check_seed=True)

    assert not docs
    assert [call.args[0].source for call in validate.await_args_list] == list(
        pages
    )
    assert crawler._already_visited[_Link(href=f"{root}code")].depth == 1


@pytest.mark.asyncio
async def test_website_link_is_doc_external_collects_html_doc(
    crawler_setup, monkeypatch
):
    """External non-PDF pages should be collected as HTML docs"""

    crawler = crawler_setup["crawler"]
    link = _Link(
        title="External",
        href="https://other.com/file",
        base_domain="https://example.com",
    )

    async def fake_get_text_no_err(_url, _depth):  # ruff:ignore[unused-async]
        return "<html>external</html>"

    async def fake_tempfile_call(_doc, _text):  # ruff:ignore[unused-async]
        return None

    monkeypatch.setattr(crawler, "_try_fetch_html", fake_get_text_no_err)
    monkeypatch.setattr(
        website_crawl.TempFileCache, "call", fake_tempfile_call
    )

    assert await crawler._website_link_is_doc(link, 0, 0)
    assert len(crawler._out_docs) == 1
    assert crawler._out_docs[0].attrs["source"] == link.href


@pytest.mark.asyncio
async def test_website_link_is_doc_external_sets_cache_fn(
    crawler_setup, monkeypatch
):
    """External HTML docs should store returned cache filename"""

    crawler = crawler_setup["crawler"]
    link = _Link(
        title="External",
        href="https://other.com/file",
        base_domain="https://example.com",
    )
    cache_fn = Path("/tmp/external-cache.html")  # ruff:ignore[hardcoded-temp-file]

    async def fake_get_text_no_err(_url, _depth):  # ruff:ignore[unused-async]
        return "<html>external</html>"

    async def fake_tempfile_call(_doc, _text):  # ruff:ignore[unused-async]
        return cache_fn

    monkeypatch.setattr(crawler, "_try_fetch_html", fake_get_text_no_err)
    monkeypatch.setattr(
        website_crawl.TempFileCache, "call", fake_tempfile_call
    )

    assert await crawler._website_link_is_doc(link, 0, 0)
    assert len(crawler._out_docs) == 1
    assert crawler._out_docs[0].attrs["cache_fn"] == cache_fn


@pytest.mark.asyncio
async def test_crawl_pdf_probe_skips_html(mocker):
    """A misleading PDF URL must not render HTML during the PDF probe"""
    loader = website_crawl._PDFOnlyLoader(
        pdf_read_coroutine=mocker.AsyncMock()
    )
    render = mocker.patch.object(loader.html_loader, "fetch")
    mocker.patch.object(
        loader.content_fetcher,
        "fetch",
        return_value=(b"<html>not a PDF</html>", "application/pdf", None, {}),
    )
    doc = await loader.fetch("https://example.com/download.pdf")

    assert doc.empty
    render.assert_not_awaited()
    loader.pdf_read_coroutine.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("header", [b"archive copy\n%PDF-", b"xxxxx"])
async def test_crawl_pdf_probe_recovers_nonstandard_header(
    mocker, test_data_files_dir, header
):
    """Poppler-readable PDFs need no leading magic bytes or MIME hint"""
    raw = (test_data_files_dir / "Caneadea New York.pdf").read_bytes()
    raw = raw.replace(b"%PDF-", header, 1)
    loader = website_crawl._PDFOnlyLoader()
    mocker.patch.object(
        loader.content_fetcher,
        "fetch",
        return_value=(raw, "text/html", None, {}),
    )
    doc = await loader.fetch("https://example.com/archive")

    assert isinstance(doc, PDFDocument)
    assert len(doc.pages) == 3
    assert not doc.empty


@pytest.mark.asyncio
async def test_crawl_pdf_probe_preserves_ocr_and_cache(mocker):
    """An extensionless scanned PDF is read, OCRed and cached"""
    raw = b"%PDF-1.7\n"
    scanned = PDFDocument(["A zoning permit is required before construction."])
    loader = website_crawl._PDFOnlyLoader(
        pdf_read_coroutine=mocker.AsyncMock(return_value=PDFDocument([])),
        pdf_ocr_read_coroutine=mocker.AsyncMock(return_value=scanned),
        file_cache_coroutine=mocker.AsyncMock(return_value="cached.pdf"),
    )
    mocker.patch.object(
        loader.content_fetcher,
        "fetch",
        return_value=(raw, "application/octet-stream", None, {}),
    )
    url = "https://example.com/download"
    doc = await loader.fetch(url)

    assert doc is scanned
    assert doc.attrs["source"] == url
    assert doc.attrs["cache_fn"] == "cached.pdf"
    loader.pdf_ocr_read_coroutine.assert_awaited_once_with(raw)
    loader.file_cache_coroutine.assert_awaited_once_with(doc, raw)


@pytest.mark.asyncio
async def test_website_link_is_pdf_accepts_docling_pdf(crawler_setup):
    """Docling PDF docs should be treated as PDF candidates"""

    crawler = crawler_setup["crawler"]

    class DummyDoclingPDFDocument:
        def __init__(self, source):
            self.text = "docling pdf"
            self.attrs = {"source": source, "doc_type": "pdf"}
            self.pages = ["docling pdf"]

    link = _Link(
        title="Docling PDF",
        href="https://example.com/doc.pdf",
        base_domain="https://example.com",
    )
    crawler.fast_afl.loader_docs[link.href] = DummyDoclingPDFDocument(
        link.href
    )

    assert await crawler._website_link_is_pdf(link, 2, 88)
    assert crawler._out_docs[-1].attrs[_DEPTH_KEY] == 2
    assert crawler._out_docs[-1].attrs[_SCORE_KEY] == 88


@pytest.mark.asyncio
async def test_website_link_is_pdf_adds_document(crawler_setup):
    """PDF links should be fetched and appended to output docs"""

    crawler = crawler_setup["crawler"]
    loader_docs = crawler_setup["loader_docs"]
    pdf_cls = crawler_setup["pdf_cls"]

    link = _Link(
        title="PDF",
        href="https://example.com/doc.pdf",
        base_domain="https://example.com",
    )
    loader_docs[link.href] = pdf_cls(
        "keep document", attrs={"source": link.href}
    )

    assert await crawler._website_link_is_pdf(link, depth=1, score=7)
    assert crawler._out_docs[-1].attrs[_DEPTH_KEY] == 1
    assert crawler._out_docs[-1].attrs[_SCORE_KEY] == 7


@pytest.mark.asyncio
async def test_website_link_is_pdf_handles_exception(crawler_setup):
    """Errors during PDF fetch should be logged and ignored"""

    crawler = crawler_setup["crawler"]
    loader_docs = crawler_setup["loader_docs"]
    link = _Link(
        title="Bad PDF",
        href="https://example.com/bad.pdf",
        base_domain="https://example.com",
    )
    loader_docs[link.href] = RuntimeError("error")

    assert not await crawler._website_link_is_pdf(link, depth=0, score=0)
    assert all(
        doc.attrs.get("source") != link.href for doc in crawler._out_docs
    )


@pytest.mark.asyncio
async def test_website_link_as_html_doc_adds_document(
    crawler_setup, monkeypatch
):
    """HTML pages should be converted into HTML document objects"""

    crawler = crawler_setup["crawler"]

    async def fake_get_text(self, url, depth):
        await asyncio.sleep(0)
        return "<html>keep content</html>"

    monkeypatch.setattr(
        crawler,
        "_try_fetch_html",
        types.MethodType(fake_get_text, crawler),
    )

    async def fake_tempfile_call(_doc, _text):  # ruff:ignore[unused-async]
        return None

    monkeypatch.setattr(
        website_crawl.TempFileCache, "call", fake_tempfile_call
    )

    link = _Link(
        title="HTML",
        href="https://example.com/page",
        base_domain="https://example.com",
    )
    assert await crawler._website_link_as_html_doc(link, depth=2, score=9)
    doc = crawler._out_docs[-1]
    assert doc.attrs[_DEPTH_KEY] == 2
    assert doc.attrs[_SCORE_KEY] == 9
    assert "keep" in doc.text
    assert doc.attrs["source"] == "https://example.com/page"


@pytest.mark.asyncio
async def test_rank_page_links_skips_inconsistent_domain(
    crawler_setup, monkeypatch
):
    """No links should be fetched when the domain changes"""

    crawler = crawler_setup["crawler"]

    async def fail_get_text(self, url, depth):
        await asyncio.sleep(0)
        raise AssertionError("Should not fetch external domains")

    monkeypatch.setattr(
        crawler,
        "_try_fetch_html",
        types.MethodType(fail_get_text, crawler),
    )

    link = _Link(
        title="External",
        href="https://other.com/page",
        base_domain="https://example.com",
    )
    assert await crawler._rank_page_links(link, depth=0) == []


@pytest.mark.asyncio
async def test_rank_page_links_returns_sorted_scores(
    crawler_setup, monkeypatch
):
    """Links should be scored and returned in descending order"""

    crawler = crawler_setup["crawler"]

    async def fake_get_text(self, url, depth):
        await asyncio.sleep(0)
        return """
        <a href="/keep.pdf">Keep</a>
        <a href="/other.pdf">Other</a>
        <a href="/normal">Normal</a>
        """

    async def scorer(urls):
        await asyncio.sleep(0)
        score_map = {
            "https://example.com/keep.pdf": 30,
            "https://example.com/other.pdf": 20,
            "https://example.com/normal": 10,
        }
        for info in urls:
            info["score"] = score_map[info["href"]]
        return urls

    monkeypatch.setattr(
        crawler,
        "_try_fetch_html",
        types.MethodType(fake_get_text, crawler),
    )
    crawler.url_scorer = scorer

    link = _Link(
        title="Base",
        href="https://example.com/index",
        base_domain="https://example.com",
    )
    results = await crawler._rank_page_links(link, depth=0)
    assert [item["score"] for item in results] == [30, 20, 10]
    assert results[0]["title"] == "Keep"


@pytest.mark.asyncio
async def test_get_text_no_err_handles_playwright_error(
    crawler_setup, monkeypatch
):
    """Playwright errors should yield empty string safely"""

    crawler = crawler_setup["crawler"]

    async def raise_error(self, url, depth):
        await asyncio.sleep(0)
        raise website_crawl.PlaywrightError("error")

    monkeypatch.setattr(
        crawler,
        "_fetch_html",
        types.MethodType(raise_error, crawler),
    )
    assert not await crawler._try_fetch_html("https://example.com", depth=0)


@pytest.fixture
def playwright_page(monkeypatch):
    """Provide an in-memory page for crawler browser interactions"""

    page = StubPage("")

    class StubBrowser:
        def __init__(self, page):
            self.page = page

    class StubChromium:
        def __init__(self, page):
            self._page = page

        async def launch(self, **_kwargs):
            return StubBrowser(self._page)

    class StubPlaywright:
        def __init__(self, page):
            self.chromium = StubChromium(page)

    @asynccontextmanager
    async def fake_async_playwright():
        await asyncio.sleep(0)
        yield StubPlaywright(page)

    @asynccontextmanager
    async def fake_pw_page(browser, **_kwargs):
        await asyncio.sleep(0)
        yield page

    monkeypatch.setattr(
        website_crawl, "async_playwright", fake_async_playwright
    )
    monkeypatch.setattr(website_crawl, "pw_page", fake_pw_page)
    return page


@pytest.mark.asyncio
async def test_text_uses_playwright_and_collects_content(
    crawler_setup, monkeypatch, playwright_page
):
    """Ensure playwright usage collects page content and locator output"""

    crawler = crawler_setup["crawler"]
    playwright_page.html = "<html>body</html>"

    async def fake_text_from_locators(page):
        await asyncio.sleep(0)
        return ["clicked"]

    monkeypatch.setattr(
        website_crawl, "_collect_click_results", fake_text_from_locators
    )

    result = await crawler._fetch_html("https://example.com", depth=0)
    assert result == "<html>body</html>\nclicked"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "depth, seconds", [(0, 60), (1, 45), (2, 30), (3, 15), (4, 15), (8, 15)]
)
async def test_links_from_rendered_menus(
    crawler_setup, playwright_page, caplog, depth, seconds
):
    """Capture initial, hover and click links in a single browser visit"""

    url = "https://example.com/"
    zoning = '<a href="/zoning">Zoning</a>'
    playwright_page.html = zoning + '<a href="/login">Login</a>'
    playwright_page._locator_map = {
        "<nav><ul><li>Departments</li></ul></nav>": [
            StubLocator(content=zoning + '<a href="/maps">Maps</a>')
        ],
        '<span role="button">Services</span>': [
            StubLocator(content='<a href="/code">Code</a>')
        ],
    }

    with caplog.at_level(logging.DEBUG, logger=website_crawl.__name__):
        links = await crawler_setup["crawler"]._rank_page_links(
            _Link(href=url, base_domain=url), depth
        )

    assert playwright_page.waits == [seconds * 1000]
    assert playwright_page.visited == [(url, "domcontentloaded")]
    assert {link["href"] for link in links} == {
        f"{url}zoning",
        f"{url}maps",
        f"{url}code",
    }
    assert "found 5 anchors with href" in caplog.text
    assert "kept 3 unique links after filtering" in caplog.text


@pytest.mark.asyncio
async def test_should_terminate_crawl_conditions(crawler_setup):
    """Cover termination branches for callback and max pages"""

    crawler = crawler_setup["crawler"]
    test_link = _Link(
        title="Base",
        href="https://example.com/base",
        base_domain="https://example.com",
    )

    async def stop_true(out_docs):
        await asyncio.sleep(0)
        return True

    crawler._should_stop = stop_true
    assert await crawler._should_terminate_crawl()

    async def stop_false(out_docs):
        await asyncio.sleep(0)
        return False

    crawler._should_stop = stop_false
    crawler.max_pages = 1
    crawler._already_visited = {test_link: _PageVisit(0, 0)}
    assert await crawler._should_terminate_crawl()

    crawler.max_pages = 5
    crawler._already_visited = {test_link: _PageVisit(0, 10)}
    assert not await crawler._should_terminate_crawl()


@pytest.mark.asyncio
async def test_run_checks_top_scores_and_limits_links_per_score(
    crawler_setup, monkeypatch
):
    """Check only the first links within each top unique score"""

    crawler = crawler_setup["crawler"]
    crawler.num_scores_to_check_per_page = 4
    crawler.max_same_score_links_per_page = 20
    crawler.max_pages = 1000
    base_url = "https://example.com/"
    root_links = [
        {
            "title": f"Score {score} link {index}",
            "href": f"{base_url}score-{score}-link-{index}",
            "score": score,
        }
        for score in range(100, 95, -1)
        for index in range(22)
    ]

    async def fake_is_doc(_link, _depth, _score):  # ruff:ignore[unused-async]
        return False

    async def fake_get_links(link, depth):  # ruff:ignore[unused-async]
        if link.title == "Landing Page":
            return root_links
        return []

    async def fake_redirect(url, **_kwargs):  # ruff:ignore[unused-async]
        return url

    monkeypatch.setattr(crawler, "_website_link_is_doc", fake_is_doc)
    monkeypatch.setattr(crawler, "_rank_page_links", fake_get_links)
    monkeypatch.setattr(website_crawl, "get_redirected_url", fake_redirect)

    await crawler.run(base_url, crawl_timeout_s=10)

    visited_urls = {link.href for link in crawler._already_visited}
    assert len(visited_urls) == 81
    for score in range(100, 96, -1):
        assert f"{base_url}score-{score}-link-19" in visited_urls
        assert f"{base_url}score-{score}-link-20" not in visited_urls
    assert f"{base_url}score-96-link-0" not in visited_urls


@pytest.mark.asyncio
async def test_run_depth_is_inclusive_and_awaits_final_loader(
    crawler_setup, monkeypatch
):
    """Depth D checks its page, but does not discover depth D+1"""
    crawler = crawler_setup["crawler"]
    crawler.max_depth = 1
    base_url = "https://example.com/"
    page_url = f"{base_url}page"
    redirect_calls = []
    link_calls = []
    final_calls = []
    pdf_doc = crawler_setup["pdf_cls"]("keep pdf", attrs={"source": page_url})
    final_doc = crawler_setup["pdf_cls"](
        "keep parsed pdf", attrs={"source": page_url}
    )
    final_doc.empty = False
    crawler.fast_afl.loader_docs[page_url] = pdf_doc

    async def fake_get_links(link, depth):
        await asyncio.sleep(0)
        link_calls.append(link.href)
        if link.href == base_url:
            return [{"title": "Page", "href": page_url, "score": 10}]
        return [{"title": "Beyond", "href": f"{base_url}beyond", "score": 9}]

    async def fake_redirect(url, **_kwargs):
        await asyncio.sleep(0)
        redirect_calls.append(url)
        return url

    async def fake_final_fetch(url):
        final_calls.append(url)
        await asyncio.sleep(0)
        return final_doc

    monkeypatch.setattr(crawler, "_rank_page_links", fake_get_links)
    monkeypatch.setattr(website_crawl, "get_redirected_url", fake_redirect)
    monkeypatch.setattr(crawler.final_afl, "fetch", fake_final_fetch)

    docs = await crawler.run(base_url, crawl_timeout_s=10)

    assert len(docs) == 1
    assert docs[0] is final_doc
    assert docs[0].attrs[_DEPTH_KEY] == 1
    assert link_calls == [base_url]
    assert redirect_calls == [base_url, page_url]
    assert final_calls == [page_url]


@pytest.mark.asyncio
async def test_run_revisits_page_at_shorter_depth(crawler_setup, monkeypatch):
    """A shorter path can continue bounded navigation through a cycle"""
    crawler = crawler_setup["crawler"]
    crawler.max_depth = 2
    crawler.num_scores_to_check_per_page = 2
    base_url = "https://example.com/"
    page_a = f"{base_url}a"
    page_b = f"{base_url}b"
    target = f"{base_url}target.pdf"
    links_by_url = {
        base_url: [
            {"title": "A", "href": page_a, "score": 20},
            {"title": "B", "href": page_b, "score": 10},
        ],
        page_a: [{"title": "B", "href": page_b, "score": 10}],
        page_b: [
            {"title": "A cycle", "href": page_a, "score": 9},
            {"title": "Target", "href": target, "score": 8},
        ],
    }
    page_fetches = []
    discovered_docs = []

    async def fake_get_links(link, depth):
        await asyncio.sleep(0)
        page_fetches.append(link.href)
        return links_by_url.get(link.href, [])

    async def fake_is_doc(link, depth, score):
        await asyncio.sleep(0)
        if link.href != target:
            return False
        doc = crawler_setup["pdf_cls"](
            "keep target",
            attrs={"source": target, _DEPTH_KEY: depth, _SCORE_KEY: score},
        )
        crawler._out_docs.append(doc)
        discovered_docs.append(doc)
        return True

    async def fake_redirect(url, **_kwargs):
        await asyncio.sleep(0)
        return url

    async def fake_final_fetch(url):
        await asyncio.sleep(0)
        final_doc = crawler_setup["pdf_cls"](
            "parsed target", attrs={"source": url}
        )
        final_doc.empty = False
        return final_doc

    monkeypatch.setattr(crawler, "_rank_page_links", fake_get_links)
    monkeypatch.setattr(crawler, "_website_link_is_doc", fake_is_doc)
    monkeypatch.setattr(website_crawl, "get_redirected_url", fake_redirect)
    monkeypatch.setattr(crawler.final_afl, "fetch", fake_final_fetch)

    docs = await crawler.run(base_url, crawl_timeout_s=10)

    assert len(docs) == 1
    assert len(discovered_docs) == 1
    assert crawler._already_visited[_Link(href=page_b)].depth == 1
    assert page_fetches.count(page_b) == 1
    assert docs[0].attrs[_DEPTH_KEY] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("source_name", ["ordinance.pdf", "canonical.pdf"])
@pytest.mark.parametrize("accepted", [True, False])
async def test_run_skips_known_pdf_at_shorter_depth(
    crawler_setup, monkeypatch, tmp_path, source_name, accepted
):
    """A PDF found through a deeper path is not fetched again"""
    crawler = crawler_setup["crawler"]
    crawler.max_depth = 3
    crawler.max_pages = 100
    crawler.num_scores_to_check_per_page = 2
    base_url = "https://example.com/"
    target = f"{base_url}ordinance.pdf"
    source = f"{base_url}{source_name}"
    pages = {
        base_url: (
            '<a href="departments">Departments</a>'
            '<a href="ordinance.pdf">Ordinance PDF</a>'
            f'<a href="{source_name}">Source alias</a>'
        ),
        f"{base_url}departments": '<a href="planning">Planning</a>',
        f"{base_url}planning": '<a href="ordinance.pdf">Ordinance PDF</a>',
    }
    page_files = {}
    for index, (url, html) in enumerate(pages.items()):
        page_file = tmp_path / f"page_{index}.html"
        page_file.write_text(html, encoding="utf-8")
        page_files[url] = page_file

    pdf_doc = crawler_setup["pdf_cls"](
        "keep pdf" if accepted else "rejected pdf", attrs={"source": source}
    )
    pdf_doc.empty = False
    crawler.fast_afl.loader_docs[target] = pdf_doc
    crawler.final_afl.loader_docs[source] = pdf_doc

    async def fake_get_text(url, depth):
        await asyncio.sleep(0)
        return page_files[url].read_text(encoding="utf-8")

    async def scorer(links):
        await asyncio.sleep(0)
        for link in links:
            link["score"] = 20 if link["title"] == "Departments" else 10
        return links

    monkeypatch.setattr(crawler, "_fetch_html", fake_get_text)
    crawler.url_scorer = scorer

    docs = await crawler.run(base_url, crawl_timeout_s=10)

    assert crawler.fast_afl.fetch_calls.count(target) == 1
    assert crawler.final_afl.fetch_calls == ([source] if accepted else [])
    assert docs == ([pdf_doc] if accepted else [])
    assert pdf_doc.attrs[_DEPTH_KEY] == 3
    if source != target:
        assert source not in crawler.fast_afl.fetch_calls
    visit = crawler._already_visited[_Link(href=target)]
    assert visit.depth == 3
    assert visit.is_document
    assert visit.source == source
    assert len(crawler._already_visited) == 4


@pytest.mark.parametrize(
    "is_document, depth, expected",
    [
        (False, 1, True),
        (False, 3, False),
        (False, 4, False),
        (True, 1, False),
        (True, 3, False),
        (True, 4, False),
    ],
)
def test_page_visit_revisit_policy(is_document, depth, expected):
    """Only shallower navigation-page visits are eligible for revisiting"""
    visit = _PageVisit(3, 10)
    visit.is_document = is_document

    assert visit.can_revisit(depth) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("max_depth, expected_fetches", [(None, 0), (3, 1)])
async def test_run_revisits_only_with_depth_limit(
    crawler_setup, monkeypatch, max_depth, expected_fetches
):
    """The crawler permits shallower revisits only with a depth limit"""
    crawler = crawler_setup["crawler"]
    crawler.max_depth = max_depth
    base_url = "https://example.com/"
    link = _Link(href=f"{base_url}planning", base_domain=base_url)
    crawler._already_visited[link] = _PageVisit(3, 10)

    async def fake_get_text(url, depth):
        await asyncio.sleep(0)
        return ""

    monkeypatch.setattr(crawler, "_fetch_html", fake_get_text)

    await crawler._run(base_url, link=link, depth=1, score=10)

    assert crawler.fast_afl.fetch_calls == [link.href] * expected_fetches
    assert crawler._already_visited[link].depth == (
        1 if max_depth is not None else 3
    )


@pytest.mark.asyncio
async def test_pdf_documents_are_deduplicated_by_source(crawler_setup):
    """Distinct PDF URLs resolving to one source produce one output doc"""
    crawler = crawler_setup["crawler"]
    pdf_doc = crawler_setup["pdf_cls"](
        "keep pdf", attrs={"source": "https://example.com/shared.pdf"}
    )
    crawler.fast_afl.loader_docs["https://example.com/first.pdf"] = pdf_doc
    crawler.fast_afl.loader_docs["https://example.com/second.pdf"] = pdf_doc
    links = [
        _Link(
            href=f"https://example.com/{name}.pdf",
            base_domain="https://example.com",
        )
        for name in ("first", "second")
    ]

    for link in links:
        await crawler._website_link_is_pdf(link, 0, 1)

    assert crawler._out_docs == [pdf_doc]
    assert len(crawler._already_visited) == 2
    for link in links:
        visit = crawler._already_visited[link]
        assert visit.is_document
        assert visit.source == "https://example.com/shared.pdf"


@pytest.mark.asyncio
async def test_download_helper_forwards_crawler_options(monkeypatch):
    """The helper forwards depth, PDF, and semaphore options"""
    captured = {}
    semaphore = asyncio.Semaphore(1)

    class StubCrawler:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def run(self, website, **_kwargs):
            captured["website"] = website
            return []

    monkeypatch.setattr(download, "COMPASSCrawler", StubCrawler)

    await download.download_jurisdiction_ordinances_from_website_compass_crawl(
        "https://example.com",
        heuristic=types.SimpleNamespace(check=lambda _text: True),
        keyword_points={},
        browser_semaphore=semaphore,
        max_depth=2,
    )

    assert captured["browser_semaphore"] is semaphore
    assert captured["max_depth"] == 2


@pytest.mark.asyncio
async def test_blacklisted_redirect_does_not_consume_crawl_limit(
    crawler_setup, monkeypatch
):
    """Rejected redirects should not count as visits or progress"""
    crawler = crawler_setup["crawler"]
    crawler.url_filter = URLPartFilter(["blocked.example"])
    crawler.max_pages = 2
    crawler.num_scores_to_check_per_page = 2
    root_links = [
        {
            "title": "Redirected",
            "href": "https://example.com/outbound",
            "score": 20,
        },
        {
            "title": "Allowed",
            "href": "https://example.com/allowed",
            "score": 10,
        },
    ]
    progress_urls = []

    async def fake_is_doc(_link, _depth, _score):  # ruff:ignore[unused-async]
        return False

    async def fake_get_links(link, depth):  # ruff:ignore[unused-async]
        return root_links if link.title == "Landing Page" else []

    async def fake_redirect(url, **_kwargs):  # ruff:ignore[unused-async]
        if url == "https://example.com/outbound":
            return "https://blocked.example/document.pdf"
        return url

    async def visit_hook(link):
        await asyncio.sleep(0)
        progress_urls.append(link.href)

    monkeypatch.setattr(crawler, "_website_link_is_doc", fake_is_doc)
    monkeypatch.setattr(crawler, "_rank_page_links", fake_get_links)
    monkeypatch.setattr(website_crawl, "get_redirected_url", fake_redirect)

    await crawler.run(
        "https://example.com/",
        crawl_timeout_s=10,
        on_new_page_visit_hook=visit_hook,
    )

    visited_urls = {link.href for link in crawler._already_visited}
    assert visited_urls == {
        "https://example.com/",
        "https://example.com/allowed",
    }
    assert progress_urls == [
        "https://example.com/",
        "https://example.com/allowed",
    ]


def test_top_scored_links_excludes_zero_scores(crawler_setup):
    """Do not crawl links that have no keyword relevance"""

    crawler = crawler_setup["crawler"]
    crawler.num_scores_to_check_per_page = 4
    page = _Link(title="Page", href="https://example.com")
    page_links = [
        {"title": "Relevant", "href": "https://example.com/a", "score": 1},
        {"title": "Unscored", "href": "https://example.com/b", "score": 0},
    ]

    assert list(crawler._top_scored_links(page_links, page)) == page_links[:1]


def test_compute_avg_score_and_depth_counts(crawler_setup):
    """Average score and depth counts reflect visited pages"""

    crawler = crawler_setup["crawler"]
    link_a = _Link(
        title="A",
        href="https://example.com/a",
        base_domain="https://example.com",
    )
    link_b = _Link(
        title="B",
        href="https://example.com/b",
        base_domain="https://example.com",
    )
    crawler._already_visited = {
        link_a: _PageVisit(0, 10),
        link_b: _PageVisit(2, 30),
    }

    assert crawler._compute_avg_link_score() == 20
    counts = crawler._crawl_depth_counts()
    assert counts[0] == 1
    assert counts[2] == 1


def test_log_crawl_stats_emits_messages(
    crawler_setup, compass_logger, assert_message_was_logged
):
    """Ensure crawl statistics are logged"""

    crawler = crawler_setup["crawler"]
    pdf_cls = crawler_setup["pdf_cls"]
    doc = pdf_cls("keep", attrs={_SCORE_KEY: 42, _DEPTH_KEY: 1})
    crawler._out_docs = [doc]
    link = _Link(
        title="A",
        href="https://example.com/a",
        base_domain="https://example.com",
    )
    crawler._already_visited = {link: _PageVisit(0, 42)}

    crawler._log_crawl_stats()
    assert_message_was_logged("Crawled 1 pages", log_level="INFO")
    assert_message_was_logged("Found 1 potential document", log_level="INFO")


@pytest.mark.asyncio
async def test_run_sorts_documents_and_resets_state(
    crawler_setup, monkeypatch
):
    """`run` should delegate to `_run`, sort docs, and reset stop callback"""

    crawler = crawler_setup["crawler"]
    pdf_doc = crawler_setup["pdf_cls"](
        "keep pdf",
        attrs={_SCORE_KEY: 10, _DEPTH_KEY: 1, "source": "pdf"},
    )
    html_doc = crawler_setup["html_cls"](
        ["keep html"],
        attrs={_SCORE_KEY: 25, _DEPTH_KEY: 2, "source": "html"},
    )

    async def fake_run(
        self,
        base_url,
        link=None,
        depth=0,
        score=0,
        on_new_page_visit_hook=None,
        check_seed=False,
    ):
        await asyncio.sleep(0)
        self._out_docs = [pdf_doc, html_doc]
        self._already_visited = {
            _Link(title="Landing", href=base_url, base_domain=base_url): (
                _PageVisit(0, 5)
            )
        }

    monkeypatch.setattr(crawler, "_run", types.MethodType(fake_run, crawler))

    async def stopper(docs):
        await asyncio.sleep(0)
        return False

    docs = await crawler.run(
        "https://example.com",
        crawl_timeout_s=3600,
        termination_callback=stopper,
    )

    assert docs == [html_doc, pdf_doc]
    assert crawler._should_stop is None


@pytest.mark.asyncio
async def test_crawl_records_steps_and_skips(crawler_setup, tmp_path):
    """A website crawl is logged under its crawler steps, with skip reasons"""
    crawler = crawler_setup["crawler"]
    crawler.url_filter = URLPartFilter(["blocked.example"])
    log = EventLog(tmp_path / "events.jsonl")
    with use_event_log(log):
        await crawler.run("https://blocked.example", crawl_timeout_s=10)
    events = [json.loads(x) for x in log.path.read_text().splitlines()]
    assert [e["type"] for e in events] == ["crawl_skipped", "crawl_finished"]
    assert events[0]["reason"] == "blacklisted"
    # each event names the crawler node of the workflow map it belongs to
    assert [e["tags"]["step"] for e in events] == [
        "collect.crawler.visit",
        "collect.crawler.done",
    ]


if __name__ == "__main__":
    pytest.main(["-q", "--show-capture=all", Path(__file__), "-rapP"])
