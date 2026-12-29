"""Custom COMPASS website crawler

Much more simplistic than the Crawl4AI crawler, but designed to access
some links that Crawl4AI cannot (such as those behind a button
interface).
"""

import asyncio
import logging
import operator
from functools import cached_property
from collections import Counter
from contextlib import AsyncExitStack
from urllib.parse import urljoin, urlsplit

from crawl4ai.models import Link as c4AILink
from bs4 import BeautifulSoup
from rebrowser_playwright.async_api import async_playwright
from rebrowser_playwright.async_api import Error as RBPlaywrightError
from playwright._impl._errors import Error as PlaywrightError  # ruff:ignore[import-private-name]
from elm.web.utilities import pw_page, PWKwargs, get_redirected_url
from elm.web.document import HTMLDocument
from elm.web.file_loader import AsyncWebFileLoader
from elm.web.website_crawl import ELMLinkScorer, _SCORE_KEY  # ruff:ignore[import-private-name]

from compass.utilities.url import (
    URLPartFilter,
    is_legal_library_url,
    normalize_domain,
    sanitize_url,
)
from compass.services.threaded import TempFileCache
from compass.web.file_loader import COMPASSWebFileLoader
from compass.utilities.parsing import is_pdf_doc, poppler_can_open
from compass.utilities.event_log import (
    document_summary,
    emit_branch,
    emit_event,
    event_step,
)


logger = logging.getLogger(__name__)
_DEPTH_KEY = "web_crawl_depth"
_MENU_INTERACTIONS = (
    (
        "hover",
        (
            "nav li, [role='navigation'] li, "
            "[aria-haspopup='menu'], [aria-haspopup='true']"
        ),
    ),
    (
        "click",
        (
            "button, summary, :is([role='button'], [aria-expanded], "
            "[aria-haspopup='menu'], [aria-haspopup='true'])"
            ":not(a[href]:not([href^='#']))"
        ),
    ),
)
_BLACKLIST_SUBSTRINGS = [
    "facebook",
    "twitter",
    "linkedin",
    "instagram",
    "youtube",
    "instagram",
    "pinterest",  # cspell: disable-line
    "tiktok",  # cspell: disable-line
    "x.com",
    "snapchat",
    "reddit",
    "mailto:",
    "tel:",
    "javascript:",
    "login",
    "signup",
    "sign up",
    "signin",
    "sign in",
    "register",
    "subscribe",
    "donate",
    "shop",
    "cart",
    "careers",
    "event",
    "events",
    "calendar",
]
DOC_THRESHOLD = 5
"""Default max documents to collect before terminating COMPASS crawl"""


class COMPASSLinkScorer(ELMLinkScorer):
    """Custom URL scorer for COMPASS website crawling"""

    def _assign_value(self, text):
        """Score based on the presence of keywords in link text"""
        score = 0
        text = text.casefold().replace("plant", "")
        for kw, kw_score in self.keyword_points.items():
            if kw in text:
                score += kw_score
        return score


class _Link(c4AILink):
    """Crawl4AI Link subclass with a few utilities"""

    def __hash__(self):
        return hash(self.href.casefold())

    def __repr__(self):
        return (
            f"Link(title={self.title!r}, href={self.href!r}, "
            f"base_domain={self.base_domain!r})"
        )

    def __str__(self):
        return f"{self.title} ({self.href})"

    def __eq__(self, other):
        if isinstance(other, str):
            return self.href.casefold() == other.casefold()

        if not isinstance(other, c4AILink):
            return NotImplemented
        return self.href.casefold() == other.href.casefold()

    @cached_property
    def consistent_domain(self):
        """bool: ``True`` if the link is from the base domain"""
        norm_b = normalize_domain(self.base_domain)
        norm_href = normalize_domain(self.href)
        is_consistent = norm_href == norm_b or (
            bool(norm_b) and norm_href.endswith(f".{norm_b}")
        )
        logger.trace(
            "Consistent domain between %s and %s: %r",
            norm_href,
            norm_b,
            is_consistent,
        )
        return is_consistent

    @property
    def resembles_pdf(self):
        """bool: ``True`` if the link has "pdf" in title or href"""
        return "pdf" in self.title.casefold() or "pdf" in self.href.casefold()


class _PageVisit:
    """Decide how to handle HTML and traversal for a visited URL

    Navigation pages may be revisited at a shallower depth when crawling
    with a depth limit, even when their HTML is also a candidate.
    PDFs and external pages are terminal regardless of validation.
    """

    def __init__(self, link, depth, score, *, check_seed=False):
        """

        Parameters
        ----------
        link : _Link
            URL being visited and its relationship to the crawl domain.
        depth : int
            Link depth of this visit, with the landing page at zero.
        score : float
            Relevance score assigned to the link for this visit.
        check_seed : bool, default=False
            Check landing-page HTML even if a previous crawl checked
            the URL. By default, ``False``.
        """
        self.depth = depth
        self.score = score
        self.is_terminal = not link.consistent_domain
        self.force_html_check = depth == 0 and check_seed
        self.check_html = (
            self.force_html_check
            or not link.consistent_domain
            or is_legal_library_url(link.href)
        )

    def can_revisit(self, depth):
        """Check whether a navigation-page visit is shallower

        Parameters
        ----------
        depth : int
            Link depth of the proposed visit.

        Returns
        -------
        bool
            Whether this is a shallower visit to a navigation page.
        """
        return not self.is_terminal and depth < self.depth


class _PDFOnlyLoader(AsyncWebFileLoader):
    """Check downloaded bytes for a PDF without rendering HTML"""

    async def _fetch_doc(self, url):
        """Parse and optionally OCR recognizable PDF responses"""
        response = await self.content_fetcher.fetch(url)
        if response is None:
            return HTMLDocument(pages=[]), None

        raw = response[0]
        if not await asyncio.to_thread(poppler_can_open, raw):
            logger.debug(
                "Poppler did not recognize the response from %r as a PDF", url
            )
            return HTMLDocument(pages=[]), None

        doc = await self.pdf_read_coroutine(raw, **self.pdf_read_kwargs)
        if doc.empty and self.pdf_ocr_read_coroutine:
            doc = await self.pdf_ocr_read_coroutine(
                raw, **self.pdf_read_kwargs
            )
        return doc, raw


class COMPASSCrawler:
    """A simple website crawler to search for ordinance documents"""

    # ruff:ignore[too-many-parameters,too-many-positional-parameters]
    def __init__(
        self,
        validator,
        url_scorer,
        file_loader_kwargs=None,
        already_visited=None,
        browser_semaphore=None,
        num_link_scores_to_check_per_page=4,
        max_pages=100,
        max_same_score_links_per_page=20,
        url_ignore_substrings=None,
        url_keep_substrings=None,
        max_depth=None,
    ):
        """

        Parameters
        ----------
        validator : callable
            An async callable that takes a document instance (containing
            the text from a PDF or a webpage) and returns a boolean
            indicating whether the text passes the validation check.
            This is used to determine whether or not to keep (i.e.
            return) the document.
        url_scorer : callable
            An async callable that takes a list of dictionaries
            containing URL information and assigns each dictionary a
            `score` key representing the score for that URL. The input
            URL dictionaries will each have at least one key: "href".
            This key will contain the URL of the link. The dictionary
            may also have other attributes such as "title", which
            contains the link title text.
        file_loader_kwargs : dict, optional
            Additional keyword-value argument pairs to pass to the
            :class:`~elm.web.file_loader.AsyncWebFileLoader` class. If
            this dictionary contains the ``pw_launch_kwargs`` key, it's
            value (assumes to be another dictionary) will be used to
            initialize the playwright instances used for the crawl.
            By default, ``None``.
        already_visited : set, optional
            A set of URLs (either strings or ``Link`` objects)
            that have already been visited. This is used to avoid
            re-visiting links that have already been checked.
            By default, ``None``.
        browser_semaphore : :class:`asyncio.Semaphore`, optional
            Semaphore instance that can be used to limit the number of
            playwright browsers open concurrently. If ``None``, no
            limits are applied. By default, ``None``.
        num_link_scores_to_check_per_page : int, default=4
            Number of top unique-scoring links per page to use for
            recursive crawling. This helps the crawl stay focused on the
            most likely links to contain documents of interest.
        max_pages : int, default=100
            Maximum number of pages to crawl before terminating,
            regardless of whether the document was found or not.
            By default, ``100``.
        max_same_score_links_per_page : int, default=20
            Maximum number of links with the same score to check per
            page. This helps prevent the crawler from spending too much
            time on links that have identical scores.
            By default, ``20``.
        url_ignore_substrings : iterable of str, optional
            URL parts that exclude matching crawl candidates. By
            default, ``None``.
        url_keep_substrings : iterable of str, optional
            URL parts that override all crawl blacklist matches. By
            default, ``None``.
        max_depth : int, optional
            Maximum link depth to check, including the starting page at
            depth zero. By default, ``None`` (unlimited).
        """
        self.validator = validator
        self.url_scorer = url_scorer
        self.num_scores_to_check_per_page = num_link_scores_to_check_per_page
        self.checked_in_previous_run = already_visited or set()
        self.max_pages = max_pages
        self.max_same_score_links_per_page = max_same_score_links_per_page
        self.max_depth = max_depth
        self.url_filter = URLPartFilter(
            [*_BLACKLIST_SUBSTRINGS, *(url_ignore_substrings or [])],
            url_keep_substrings,
        )

        file_loader_kwargs = file_loader_kwargs or {}
        flk = {"verify_ssl": False}
        flk.update(file_loader_kwargs or {})

        # Fast file loader that always uses poppler
        self.fast_afl = _PDFOnlyLoader(**flk)

        # best parsing file loader selected by user
        self.final_afl = COMPASSWebFileLoader(**flk)

        self.pw_launch_kwargs = PWKwargs.launch_kwargs()
        self.pw_launch_kwargs.update(
            file_loader_kwargs.get("pw_launch_kwargs") or {}
        )
        self.browser_semaphore = (
            AsyncExitStack()
            if browser_semaphore is None
            else browser_semaphore
        )

        self._out_docs = []
        self._already_visited = {}
        self._document_urls = set()
        self._failed_external_domains = set()
        self._should_stop = None

    async def run(
        self,
        base_url,
        crawl_timeout_s,
        termination_callback=None,
        on_new_page_visit_hook=None,
        check_seed=False,
    ):
        """Run the COMPASS website crawler

        Parameters
        ----------
        base_url : str
            URL of the website to start crawling from.
        crawl_timeout_s : float, optional
            A float representing the maximum time in seconds to allow
            the crawl to run.
        termination_callback : callable, optional
            An async callable that takes a list of documents and returns
            a boolean indicating whether to stop crawling. If ``None``,
            the crawl will simply terminates when :obj:`DOC_THRESHOLD`
            number of documents have been found. By default, ``None``.
        on_new_page_visit_hook : callable, optional
            An async callable that is called every time a new page is
            found during the crawl. The callable should accept a single
            argument, which is the page ``Link`` instance.
            If ``None``, no additional processing is done on new pages.
            By default, ``None``.
        check_seed : bool, default=False
            Also check ordinary starting HTML as a document. PDFs and
            legal library HTML are always candidates. By default,
            ``False``.

        Returns
        -------
        list
            List of document instances that passed the validation
            check. Each document contains the text from a PDF or HTML
            page and a `source` attribute with the document URL.
            This list may be empty if no documents are found.
        """
        self._should_stop = termination_callback or _default_found_enough_docs
        with event_step("collect.crawler"):
            await self._run_with_timeout(
                base_url, crawl_timeout_s, on_new_page_visit_hook, check_seed
            )
            with event_step("collect.crawler.done"):
                emit_event(
                    "crawl_finished",
                    pages_visited=len(self._already_visited),
                    documents=[
                        document_summary(doc) for doc in self._out_docs
                    ],
                )
        self._should_stop = None
        self._log_crawl_stats()
        self._out_docs.sort(key=lambda x: -1 * x.attrs[_SCORE_KEY])
        return self._out_docs

    async def _run_with_timeout(
        self, base_url, crawl_timeout_s, on_new_page_visit_hook, check_seed
    ):
        """Crawl until done, the deadline passes, or an error occurs"""
        try:
            async with asyncio.timeout(crawl_timeout_s):
                await self._run(
                    base_url,
                    on_new_page_visit_hook=on_new_page_visit_hook,
                    check_seed=check_seed,
                )
        except TimeoutError:
            logger.exception(
                "COMPASS Website crawl deadline (%s) exceeded for %r; "
                "returning %d collected crawl docs",
                f"{int(crawl_timeout_s):,d}s",
                base_url,
                len(self._out_docs),
            )
        except Exception:
            logger.exception(
                "Error collecting documents using COMPASS web crawl for %r; "
                "returning %d collected crawl docs",
                base_url,
                len(self._out_docs),
            )

    async def _run(
        self,
        base_url,
        link=None,
        depth=0,
        score=0,
        on_new_page_visit_hook=None,
        check_seed=False,
    ):
        """Recursive web crawl function"""
        if link is None:
            base_url, link = await self._reset_crawl(base_url)
            logger.debug(
                "Starting COMPASS crawl for base URL: %s\nLink: %r",
                base_url,
                link,
            )

        if self.url_filter.blacklist_match(link.href) is not None:
            logger.debug("Skipping blacklisted URL: %s", link.href)
            with event_step("collect.crawler.visit"):
                emit_event(
                    "crawl_skipped", url=link.href, reason="blacklisted"
                )
            return

        if not self._should_continue_page_crawl(link, depth):
            return

        if on_new_page_visit_hook:
            await on_new_page_visit_hook(link)

        visit = _PageVisit(link, depth, score, check_seed=check_seed)
        self._already_visited[link] = visit
        logger.trace("self._already_visited=%r", self._already_visited)
        with event_step("collect.crawler.visit"):
            emit_event(
                "crawl_visit",
                url=link.href,
                title=link.title,
                depth=depth,
                score=score,
            )

        page_links = await self._visit_page(link, visit)
        if page_links is not None:
            await self._follow_links(
                link, depth, page_links, on_new_page_visit_hook
            )

    async def _follow_links(
        self, link, depth, page_links, on_new_page_visit_hook
    ):
        """Follow ranked links until the crawl should stop"""
        base_url = link.base_domain
        chosen = list(self._top_scored_links(page_links, link))
        with event_step("collect.crawler.links"):
            emit_event(
                "crawl_links",
                url=link.href,
                links_found=len(page_links),
                chosen=[
                    {
                        "url": x["href"],
                        "title": x["title"],
                        "score": x["score"],
                    }
                    for x in chosen
                ],
            )
        for next_link in chosen:
            next_href = await get_redirected_url(
                next_link["href"], verify=False
            )
            await self._run(
                base_url,
                link=_Link(
                    title=next_link["title"],
                    href=next_href,
                    base_domain=base_url,
                ),
                depth=depth + 1,
                score=next_link["score"],
                on_new_page_visit_hook=on_new_page_visit_hook,
                check_seed=False,  # no longer on seed url
            )

            stop = await self._should_terminate_crawl()
            emit_branch(
                "collect.crawler.stop", "stop" if stop else "keep going"
            )
            if stop:
                break

    async def _visit_page(self, link, visit):
        """Validate a new document and return any links to explore"""
        checked = link.href.casefold() in self._document_urls or (
            link.consistent_domain and link in self.checked_in_previous_run
        )
        if checked and not visit.force_html_check:
            return await self._links_to_explore(link, visit, html=None)

        doc = None if checked else await self._pdf_candidate(link)
        html = None
        if doc is not None:
            visit.is_terminal = True
        elif visit.check_html:
            doc, html = await self._html_candidate(link, visit.depth)

        await self._check_candidate(link, visit, doc)
        return await self._links_to_explore(link, visit, html)

    async def _check_candidate(self, link, visit, doc):
        """Validate each new candidate once and keep it if accepted"""
        if doc is None or not self._record_document(link, doc):
            emit_branch("collect.crawler.is_document", "no")
            return

        doc.attrs[_DEPTH_KEY] = visit.depth
        doc.attrs[_SCORE_KEY] = visit.score
        emit_branch("collect.crawler.is_document", "yes")
        with event_step("collect.crawler.validate"):
            emit_event(
                "crawl_document_found", url=link.href, depth=visit.depth
            )
            passed = await self.validator(doc)
            emit_event(
                "crawl_document_validated",
                url=doc.attrs.get("source"),
                passed=bool(passed),
            )
            if passed:
                logger.debug("    - Document passed validation check!")
                try:
                    final_doc = await self._load_final_doc(doc, link.href)
                except asyncio.CancelledError:
                    self._out_docs.append(doc)
                    raise
                self._out_docs.append(final_doc)
        emit_branch("collect.crawler.validate", "yes" if passed else "no")

    def _record_document(self, link, doc):
        """Remember both URLs even when validation rejects the doc"""
        source = doc.attrs.get("source", link.href).casefold()
        is_new = source not in self._document_urls
        self._document_urls.update((link.href.casefold(), source))
        return is_new

    async def _links_to_explore(self, link, visit, html):
        """Rank links within crawl limits, reusing any rendered HTML"""
        if visit.is_terminal or (
            self.max_depth is not None and visit.depth >= self.max_depth
        ):
            return None

        if html is None:
            return await self._rank_page_links(link, visit.depth)
        if await self._should_terminate_crawl():
            return None
        return await self._rank_html_links(link, html)

    async def _load_final_doc(self, old_doc, link):
        """Reload an accepted candidate, falling back to the original"""
        link = old_doc.attrs.get("source", link)
        try:
            doc = await self.final_afl.fetch(link)
            doc.attrs[_DEPTH_KEY] = old_doc.attrs[_DEPTH_KEY]
            doc.attrs[_SCORE_KEY] = old_doc.attrs[_SCORE_KEY]
            if not doc.empty:
                return doc
        except KeyboardInterrupt:
            raise
        except Exception as e:
            msg = (
                "Encountered error of type %r while trying to fetch "
                "content from %s"
            )
            err_type = type(e)
            logger.exception(msg, err_type, link)
        return old_doc

    async def _reset_crawl(self, base_url):
        """Reset crawl state and initialize crawling link"""
        self._out_docs = []
        self._already_visited = {}
        self._document_urls = set()
        self._failed_external_domains = set()
        base_url = sanitize_url(base_url)
        base_url = await get_redirected_url(base_url, verify=False)
        return base_url, _Link(
            title="Landing Page",
            href=sanitize_url(urljoin(base_url, base_url.split(" ")[0])),
            base_domain=base_url,
        )

    async def _pdf_candidate(self, link):
        """Return the PDF at an eligible URL, if any"""
        if not link.consistent_domain and not link.resembles_pdf:
            logger.debug(
                "Skipping external non-PDF candidate: %s",
                link.href,
            )
            return None

        parsed = urlsplit(link.href)
        if parsed.scheme not in {"http", "https"}:
            logger.debug("Skipping non-http URL: %s", link.href)
            return None

        if (
            not link.consistent_domain
            and parsed.netloc.casefold() in self._failed_external_domains
        ):
            logger.debug(
                "Skipping external domain after previous fetch failure: %s",
                parsed.netloc,
            )
            return None

        logger.debug("Loading Link: %s", link)
        return await self._fetch_pdf(link, parsed)

    async def _fetch_pdf(self, link, parsed):
        """Fetch a PDF and remember failed external domains"""
        try:
            doc = await self.fast_afl.fetch(link.href)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            msg = (
                "Encountered error of type %r while trying to fetch "
                "content from %s"
            )
            err_type = type(e)
            logger.exception(msg, err_type, link)
            if not link.consistent_domain and parsed.netloc:
                self._failed_external_domains.add(parsed.netloc.casefold())
            return None

        if is_pdf_doc(doc):
            logger.debug("    - Found PDF!")
            return doc

        return None

    async def _html_candidate(self, link, depth):
        """Return an HTML document and its markup for link discovery"""
        logger.debug("Loading Link as HTML: %s", link)

        html_text = await self._try_fetch_html(link.href, depth)

        doc = HTMLDocument([html_text], attrs={"source": link.href})

        cache_fn = await TempFileCache.call(doc, doc.text)
        if cache_fn is not None:
            doc.attrs["cache_fn"] = cache_fn

        return doc, html_text

    def _should_continue_page_crawl(self, link, depth):
        """Determine whether the crawler should continue crawling"""
        previous_visit = self._already_visited.get(link)
        if (
            previous_visit is not None
            and self.max_depth is not None
            and previous_visit.can_revisit(depth)
        ):
            return True

        if link.href.casefold() in self._document_urls:
            logger.debug("Skipping previously checked document: %s", link.href)
            with event_step("collect.crawler.visit"):
                emit_event(
                    "crawl_skipped", url=link.href, reason="already_collected"
                )
            return False

        return previous_visit is None

    async def _rank_page_links(self, link, depth):
        """Get all links from a page sorted by relevance score"""
        if not link.consistent_domain:
            logger.debug("Detected new domain, stopping link discovery")
            return []

        html_text = await self._try_fetch_html(link.href, depth)
        return await self._rank_html_links(link, html_text)

    async def _rank_html_links(self, link, html_text):
        """Rank links from the rendered page"""
        page_links = []
        if html_text:
            page_links = _extract_links_from_html(
                html_text, base_url=link.href, url_filter=self.url_filter
            )
            page_links = await self.url_scorer(
                [dict(link) for link in page_links]
            )
            page_links = sorted(
                page_links, key=operator.itemgetter("score"), reverse=True
            )
        else:
            logger.debug("No rendered HTML available for %r", link.href)
        _debug_info_on_links(page_links)
        return page_links

    def _top_scored_links(self, page_links, link):
        """Yield the configured number of links from each top score"""
        num_link_scores_checked = 0
        num_same_score_links_checked = 0
        has_warned = False
        curr_url_score = None
        for page_link in page_links:
            page_link_score = page_link["score"]
            if page_link_score == 0:
                continue

            if curr_url_score != page_link_score:
                if self._max_score_cats_checked(num_link_scores_checked, link):
                    return
                curr_url_score = page_link_score
                num_link_scores_checked += 1
                num_same_score_links_checked = 0
                has_warned = False

            if self._max_same_score_links_checked(
                num_same_score_links_checked
            ):
                has_warned = self._warn_about_max_links(
                    has_warned, curr_url_score, link
                )
                continue

            num_same_score_links_checked += 1
            yield page_link

    def _max_score_cats_checked(self, num_link_scores_checked, link):
        """Determine if the max score categories limit is reached"""
        if num_link_scores_checked >= self.num_scores_to_check_per_page:
            logger.debug(
                "Reached max score categories (%d) to check for page: %s",
                self.num_scores_to_check_per_page,
                link.href,
            )
            return True
        return False

    def _max_same_score_links_checked(self, num_same_score_links_checked):
        """Determine if the same-score-link limit has been reached"""
        return (
            num_same_score_links_checked >= self.max_same_score_links_per_page
        )

    def _warn_about_max_links(self, has_warned, curr_url_score, link):
        """Log a warning for max links for the current score"""
        if not has_warned:
            logger.warning(
                "Reached max links (%d) to check for score %d for page: %s",
                self.max_same_score_links_per_page,
                curr_url_score,
                link.href,
            )
        return True

    async def _try_fetch_html(self, url, depth):
        """Get all text from a page; return empty string if pw error"""
        try:
            return await self._fetch_html(url, depth)

        except (PlaywrightError, RBPlaywrightError):
            logger.exception("Could not read HTML from %r", url)
            return ""

    async def _fetch_html(self, url, depth):
        """Get all html text from a page"""
        all_text = []
        render_seconds = max(15, 60 - 15 * depth)
        pw_page_kwargs = {
            "intercept_routes": True,
            "ignore_https_errors": True,
            "timeout": 180_000,
        }
        async with async_playwright() as p, self.browser_semaphore:
            browser = await p.chromium.launch(**self.pw_launch_kwargs)
            async with pw_page(browser, **pw_page_kwargs) as page:
                await page.goto(url, wait_until="domcontentloaded")
                logger.debug(
                    "Waiting %d s for JavaScript on %r at crawl depth %d",
                    render_seconds,
                    url,
                    depth,
                )
                await page.wait_for_timeout(render_seconds * 1000)
                all_text.append(await page.content())
                all_text += await _collect_click_results(page)

        return "\n".join(dict.fromkeys(all_text))

    async def _should_terminate_crawl(self):
        """Check if crawl should terminate"""
        if await self._should_stop(self._out_docs):
            logger.debug("Exiting crawl early due to user condition")
            return True

        if len(self._already_visited) >= self.max_pages:
            logger.debug("    - Too many links visited, stopping recursion")
            return True

        logger.trace(
            "Only checked %d pages, continuing crawl...",
            len(self._already_visited),
        )
        return False

    def _log_crawl_stats(self):
        """Log statistics about crawled pages and depths"""
        logger.info("Crawled %d pages", len(self._already_visited))
        logger.info("Found %d potential document(s)", len(self._out_docs))
        logger.debug("Average score: %.2f", self._compute_avg_link_score())

        logger.debug("Pages crawled by depth:")
        for depth, count in sorted(self._crawl_depth_counts().items()):
            logger.debug("  Depth %d: %d pages", depth, count)

    def _compute_avg_link_score(self):
        """Compute the average score of the crawled results"""
        if not self._already_visited:
            return 0

        return sum(
            visit.score for visit in self._already_visited.values()
        ) / len(self._already_visited)

    def _crawl_depth_counts(self):
        """Compute number of pages per depth"""
        depth_counts = Counter()
        depth_counts.update(
            visit.depth for visit in self._already_visited.values()
        )
        return depth_counts


async def _default_found_enough_docs(out_docs):  # ruff:ignore[unused-async]
    """Check if a predetermined # of documents has been found

    The number to check is set by the module-level constant
    :obj:`DOC_THRESHOLD`.
    """
    return len(out_docs) >= DOC_THRESHOLD


def _debug_info_on_links(links):
    """Send debug info on links to logger"""
    num_links = len(links)
    if num_links <= 0:
        logger.debug("Found no links!")
        return

    logger.debug("Found %d links:", len(links))

    for link in links[:3]:
        logger.debug(
            "    - %d: %s (%s)", link["score"], link["title"], link["href"]
        )
    if num_links > 3:  # ruff:ignore[magic-value-comparison]
        logger.debug("    ...")


def _extract_links_from_html(text, base_url, url_filter=None):
    """Parse HTML and extract all links"""
    soup = BeautifulSoup(text, "html.parser")
    links = [
        (a.get_text().strip(), a["href"])
        for a in soup.find_all("a", href=True)
    ]
    kept = set(_sanitized_links(links, base_url, url_filter=url_filter))
    logger.debug(
        "%s: found %d anchors with href across DOM snapshots; "
        "kept %d unique links after filtering",
        base_url,
        len(links),
        len(kept),
    )
    return kept


def _sanitized_links(links, base_url, url_filter=None):
    """Sanitized links from the given list of (title, path) tuples"""
    url_filter = url_filter or URLPartFilter(_BLACKLIST_SUBSTRINGS)
    for title, path in links:
        if not title or not path:
            continue

        href = sanitize_url(urljoin(base_url, path))
        if urlsplit(href).scheme not in {"http", "https"}:
            continue

        if _is_blacklisted(title, path, href, url_filter):
            continue

        yield _Link(title=title, text=title, href=href, base_domain=base_url)


def _is_blacklisted(title, path, url, url_filter):
    """Check whether a link title or URL is blacklisted"""
    if url_filter.is_whitelisted(url):
        return False

    title_and_path = f"{title}\n{path}".casefold()
    if any(substr in title_and_path for substr in _BLACKLIST_SUBSTRINGS):
        return True

    return url_filter.blacklist_match(url) is not None


async def _collect_click_results(page):
    """Go through locators on page and get text behind them"""
    all_text = set()
    source = page.url.partition("#")[0]
    for action, selector in _MENU_INTERACTIONS:
        text, abort = await _text_from_selector(source, page, selector, action)
        all_text.update(text)
        if abort:
            return list(all_text)

    return list(all_text)


async def _text_from_selector(source, page, selector, action):
    """Get text from all elements matching the selector"""

    logger.trace("Checking selector %r for %s", selector, action)
    locators = page.locator(selector)
    locator_count = await locators.count()
    logger.trace("    - Found %d instances", locator_count)

    all_text = set()
    for index in range(locator_count):
        try:
            text = await _locator_text(locators, index, page, action)
        except (PlaywrightError, RBPlaywrightError):
            text = None

        if page.url.partition("#")[0] != source:
            logger.debug(
                "Menu interaction left %r; keeping prior snapshots", source
            )
            return list(all_text), True

        if text:
            all_text.add(text)

    return list(all_text), False


async def _locator_text(locators, index, page, action="click"):
    """Read the DOM after revealing a menu on the page"""
    locator = locators.nth(index)

    if not await locator.is_visible():
        return None

    if not await locator.is_enabled():
        return None

    if action == "hover":
        await locator.hover(timeout=10_000)
    else:
        await locator.click(timeout=10_000)
    return await page.content()
