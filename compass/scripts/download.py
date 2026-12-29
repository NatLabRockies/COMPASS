"""Ordinance file downloading logic"""

import pprint
import logging
from datetime import date
from contextlib import AsyncExitStack

from elm.web.search.run import load_docs, search_with_fallback
from elm.web.website_crawl import (
    _SCORE_KEY,  # ruff:ignore[import-private-name]
    ELMWebsiteCrawler,
    ELMLinkScorer,
)
from elm.web.file_loader import AsyncWebFileLoader
from elm.web.utilities import filter_documents

from compass.web.search import (
    record_search_attempt,
    search_single_jurisdiction,
)
from compass.llm.calling import SchemaOutputLLMCaller
from compass.extraction import check_for_relevant_text, extract_date
from compass.services.threaded import TempFileCache, TempFileCachePB
from compass.pipeline.search.persistence import write_search_manifest_shard
from compass.validation.location import (
    DTreeJurisdictionValidator,
    JurisdictionValidator,
    JurisdictionWebsiteValidator,
)
from compass.web.file_loader import (
    COMPASSWebFileLoader,
    COMPASSLocalFileLoader,
)
from compass.web.website_crawl import COMPASSCrawler, COMPASSLinkScorer
from compass.web.priority_crawl import PriorityCrawler
from compass.utilities.url import (
    URLPartFilter,
    base_website_url,
    sanitize_url,
)
from compass.utilities.enums import LLMTasks, COMPASSDocumentCollectionStep
from compass.utilities.event_log import (
    emit_branch,
    emit_event,
    event_step,
    event_tags,
)
from compass.utilities.parsing import is_pdf_doc
from compass.pb import COMPASS_PB


logger = logging.getLogger(__name__)
_NEG_INF = -1 * float("infinity")
_COLLECTION_SCORE_KEY = "collection_step_rank"


async def download_known_urls(
    jurisdiction, urls, browser_semaphore=None, file_loader_kwargs=None
):
    """Download documents from known URLs

    Parameters
    ----------
    jurisdiction : Jurisdiction
        Jurisdiction instance representing the jurisdiction
        corresponding to the documents.
    urls : iterable of str
        Collection of URLs to download documents from.
    browser_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance that can be used to limit the number of
        downloads happening concurrently. If ``None``, no limits
        are applied. By default, ``None``.
    file_loader_kwargs : dict, optional
        Dictionary of keyword arguments pairs to initialize
        :class:`elm.web.file_loader.AsyncWebFileLoader`.
        By default, ``None``.

    Returns
    -------
    out_docs : list
        List of BaseDocument instances containing documents from the
        URL's, or an empty list if something went wrong during the
        retrieval process.

    Notes
    -----
    Requires :class:`~compass.services.threaded.TempFileCachePB`
    service to be running.
    """

    COMPASS_PB.update_jurisdiction_task(
        jurisdiction.full_name,
        description="Downloading known URL(s)...",
    )

    file_loader_kwargs = file_loader_kwargs or {}
    file_loader_kwargs.update({"file_cache_coroutine": TempFileCachePB.call})
    logger.trace(
        "kwargs for COMPASSWebFileLoader:\n%s",
        pprint.PrettyPrinter().pformat(file_loader_kwargs),
    )
    file_loader = COMPASSWebFileLoader(
        browser_semaphore=browser_semaphore, **file_loader_kwargs
    )

    async with COMPASS_PB.file_download_prog_bar(
        jurisdiction.full_name, len(urls)
    ):
        try:
            out_docs = await load_docs(urls, file_loader)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            msg = (
                "Encountered error of type %r while downloading known URLs: %r"
            )
            err_type = type(e)
            logger.exception(msg, err_type, urls)
            out_docs = []

    return out_docs


async def load_known_docs(jurisdiction, fps, local_file_loader_kwargs=None):
    """Load documents from known local paths

    Parameters
    ----------
    jurisdiction : Jurisdiction
        Jurisdiction instance representing the jurisdiction
        corresponding to the documents.
    fps : iterable of path-like
        Collection of paths to load documents from.
    local_file_loader_kwargs : dict, optional
        Dictionary of keyword arguments pairs to initialize
        :class:`~elm.web.file_loader.AsyncLocalFileLoader` (for "elm"
        file loader backend) or
        :class:`~compass.web.file_loader.AsyncLocalDoclingFileLoader`
        (for "docling" file loader backend). By default, ``None``.

    Returns
    -------
    out_docs : list
        List of BaseDocument instances containing documents from the
        paths, or an empty list if something went wrong during the
        retrieval process.

    Notes
    -----
    Requires :class:`~compass.services.threaded.TempFileCachePB`
    service to be running.
    """

    COMPASS_PB.update_jurisdiction_task(
        jurisdiction.full_name, description="Loading known document(s)..."
    )

    local_file_loader_kwargs = local_file_loader_kwargs or {}
    local_file_loader_kwargs.update(
        {"file_cache_coroutine": TempFileCachePB.call}
    )
    logger.trace(
        "kwargs for COMPASSLocalFileLoader:\n%s",
        pprint.PrettyPrinter().pformat(local_file_loader_kwargs),
    )
    fl = COMPASSLocalFileLoader(**local_file_loader_kwargs)
    async with COMPASS_PB.file_download_prog_bar(
        jurisdiction.full_name, len(fps)
    ):
        try:
            out_docs = await load_docs(fps, fl)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            msg = (
                "Encountered error of type %r while loading known documents: "
                "%r"
            )
            err_type = type(e)
            logger.exception(msg, err_type, fps)
            out_docs = []

    return out_docs


async def find_jurisdiction_website(
    jurisdiction,
    model_configs,
    file_loader_kwargs=None,
    search_semaphore=None,
    browser_semaphore=None,
    usage_tracker=None,
    url_ignore_substrings=None,
    **kwargs,
):
    """Search for the main landing page of a given jurisdiction

    This function submits two pre-determined queries based on the
    jurisdiction name, prioritizing official landing pages. Additional
    ``kwargs`` (for example, alternate search engines) can be supplied
    to fine-tune behavior.

    Parameters
    ----------
    jurisdiction : Jurisdiction
        Jurisdiction instance representing the jurisdiction to find the
        main webpage for.
    model_configs : dict
        Dictionary of :class:`~compass.llm.config.LLMConfig` instances.
        The "default" key provides a fallback for all tasks.
    file_loader_kwargs : dict, optional
        Dictionary of keyword arguments pairs to initialize
        :class:`elm.web.file_loader.AsyncWebFileLoader`. If found, the
        "pw_launch_kwargs" key in these will also be used to initialize
        the :class:`elm.web.search.google.PlaywrightGoogleLinkSearch`
        used for the Google URL search. By default, ``None``.
    search_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance that can be used to limit the number of
        playwright browsers used to submit search engine queries open
        concurrently.  If ``None``, no limits are applied.
        By default, ``None``.
    browser_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance that can be used to limit the number of
        playwright browsers open concurrently. If ``None``, no limits
        are applied. By default, ``None``.
    usage_tracker : LLMUsageTracker, optional
        Optional tracker instance to monitor token usage during
        LLM calls. By default, ``None``.
    url_ignore_substrings : list of str, optional
        URL substrings that should be excluded from search results.
        Substrings are applied case-insensitively. By default, ``None``.
    **kwargs
        Additional arguments forwarded to
        :func:`elm.web.search.run.search_with_fallback`.

    Returns
    -------
    str or None
        URL for the jurisdiction website, if found; ``None`` otherwise.
    """
    kwargs.update(file_loader_kwargs or {})

    with event_step("collect.website.search"):
        potential_website_links = await search_with_fallback(
            queries=_website_search_queries(jurisdiction),
            num_urls=3,
            url_ignore_substrings=url_ignore_substrings,
            browser_semaphore=search_semaphore,
            task_name=jurisdiction.full_name,
            on_search_hook=record_search_attempt,
            **kwargs,
        )
    potential_website_links = _normalize_website_candidates(
        potential_website_links
    )
    emit_branch(
        "collect.website.search",
        "candidates found" if potential_website_links else "no candidates",
        candidates=potential_website_links,
    )
    if not potential_website_links:
        return None

    model_config = model_configs.get(
        LLMTasks.JURISDICTION_MAIN_WEBSITE_VALIDATION,
        model_configs[LLMTasks.DEFAULT],
    )

    validator = JurisdictionWebsiteValidator(
        browser_semaphore=browser_semaphore,
        file_loader_kwargs=file_loader_kwargs,
        usage_tracker=usage_tracker,
        llm_service=model_config.llm_service,
        **model_config.llm_call_kwargs,
    )

    for index, url in enumerate(potential_website_links):
        if await validator.check(url, jurisdiction):
            return url
        more = index + 1 < len(potential_website_links)
        emit_branch("collect.website.more", "yes" if more else "no")

    return None


async def download_jurisdiction_ordinances_from_website(
    website,
    heuristic,
    keyword_points,
    file_loader_kwargs=None,
    browser_config_kwargs=None,
    crawler_config_kwargs=None,
    max_urls=100,
    pb_jurisdiction_name=None,
    return_c4ai_results=False,
    timeout_seconds=3600,
):
    """Download ordinance documents from a jurisdiction website

    Parameters
    ----------
    website : str
        URL of the jurisdiction website to search.
    heuristic : callable
        Callable taking an BaseDocument and returning ``True`` when the
        document should be kept.
    keyword_points : dict
        Dictionary of keyword points to use for scoring links.
        Keys are keywords, values are points to assign to links
        containing the keyword. If a link contains multiple keywords,
        the points are summed up.
    file_loader_kwargs : dict, optional
        Dictionary of keyword arguments pairs to initialize
        :class:`elm.web.file_loader.AsyncWebFileLoader`. If found, the
        "pw_launch_kwargs" key in these will also be used to initialize
        the :class:`elm.web.search.google.PlaywrightGoogleLinkSearch`
        used for the Google URL search. By default, ``None``.
    browser_config_kwargs : dict, optional
        Dictionary of keyword arguments pairs to initialize the
        ``crawl4ai.async_configs.BrowserConfig`` class used for the
        web crawl. By default, ``None``.
    crawler_config_kwargs : dict, optional
        Dictionary of keyword arguments pairs to initialize the
        ``crawl4ai.async_configs.CrawlerConfig`` class used for the
        web crawl. By default, ``None``.
    max_urls : int, optional
        Max number of URLs to check from the website before terminating
        the search. By default, ``100``.
    pb_jurisdiction_name : str, optional
        Optional jurisdiction name to use to update progress bar, if
        it's being used. By default, ``None``.
    return_c4ai_results : bool, default=False
        If ``True``, the crawl4ai results will be returned as a second
        return value. This is useful for debugging and examining the
        crawled URLs. If ``False``, only the documents will be returned.
        By default, ``False``.
    timeout_seconds : float, default=3600
        Maximum number of seconds to allow for the crawl before timing
        out. By default, ``3600`` (1 hour).

    Returns
    -------
    out_docs : list
        List of BaseDocument instances containing potential ordinance
        information, or an empty list if no ordinance document was
        found.
    results : list, optional
        List of crawl4ai results containing metadata about the crawled
        pages. Only returned when ``return_c4ai_results`` evaluates to
        ``True``.

    Notes
    -----
    Requires :class:`~compass.services.threaded.TempFileCache` service
    to be running.
    """

    async def _doc_heuristic(doc):  # ruff:ignore[unused-async]
        """Heuristic check for wind ordinance documents"""
        is_valid_document = heuristic.check(doc.text.lower())
        if is_valid_document and pb_jurisdiction_name:
            COMPASS_PB.update_website_crawl_doc_found(pb_jurisdiction_name)

        return is_valid_document

    async def _crawl_hook(*__, **___):  # ruff:ignore[unused-async]
        """Update progress bar as pages are searched"""
        COMPASS_PB.update_website_crawl_task(pb_jurisdiction_name, advance=1)

    flk = {"verify_ssl": False}
    flk.update(file_loader_kwargs or {})
    flk.update({"file_cache_coroutine": TempFileCache.call})

    browser_config_kwargs = browser_config_kwargs or {}
    pw_launch_kwargs = flk.get("pw_launch_kwargs", {})
    browser_config_kwargs["headless"] = pw_launch_kwargs.get("headless", True)

    logger.trace(
        "kwargs for COMPASSWebFileLoader:\n%s",
        pprint.PrettyPrinter().pformat(flk),
    )

    # Fast file loader that always uses poppler
    fast_afl = AsyncWebFileLoader(**flk)

    # best parsing file loader selected by user
    final_afl = COMPASSWebFileLoader(**flk)

    crawler = ELMWebsiteCrawler(
        validator=_doc_heuristic,
        async_file_loader=fast_afl,
        url_scorer=ELMLinkScorer(keyword_points).score,
        browser_config_kwargs=browser_config_kwargs,
        crawler_config_kwargs=crawler_config_kwargs,
        include_external=True,
        max_pages=max_urls,
        page_limit=int(max_urls * 3),
    )

    if pb_jurisdiction_name:
        COMPASS_PB.update_jurisdiction_task(
            pb_jurisdiction_name,
            description=f"Crawling (ELM) {website} for documents ...",
        )
        cpb = COMPASS_PB.website_crawl_prog_bar(pb_jurisdiction_name, max_urls)
        ch = _crawl_hook
    else:
        cpb = AsyncExitStack()
        ch = None

    async with cpb:
        crawl_result = await crawler.run_with_timeout(
            website, crawl_timeout_s=timeout_seconds, on_result_hook=ch
        )

    docs = await _finalize_doc_sources(crawl_result.documents, final_afl)
    if return_c4ai_results:
        return docs, crawl_result.raw_results

    return docs


# ruff:ignore[too-many-parameters,too-many-positional-parameters]
async def download_jurisdiction_ordinances_from_website_compass_crawl(
    website,
    heuristic,
    keyword_points,
    file_loader_kwargs=None,
    already_visited=None,
    num_link_scores_to_check_per_page=4,
    max_urls=100,
    pb_jurisdiction_name=None,
    timeout_seconds=3600,
    url_ignore_substrings=None,
    url_keep_substrings=None,
    browser_semaphore=None,
    max_depth=None,
    check_seed=False,
):
    """Download ord documents from a website using the COMPASS crawler

    The COMPASS crawler is much more simplistic than the Crawl4AI
    crawler, but is designed to access some links that Crawl4AI cannot
    (such as those behind a button interface).

    Parameters
    ----------
    website : str
        URL of the jurisdiction website to search.
    heuristic : callable
        Callable taking an BaseDocument and returning ``True`` when the
        document should be kept.
    keyword_points : dict
        Dictionary of keyword points to use for scoring links.
        Keys are keywords, values are points to assign to links
        containing the keyword. If a link contains multiple keywords,
        the points are summed up.
    file_loader_kwargs : dict, optional
        Dictionary of keyword arguments pairs to initialize
        :class:`elm.web.file_loader.AsyncWebFileLoader`. If found, the
        "pw_launch_kwargs" key in these will also be used to initialize
        the :class:`elm.web.search.google.PlaywrightGoogleLinkSearch`
        used for the Google URL search. By default, ``None``.
    already_visited : set of str, optional
        URLs that have already been crawled and should be skipped.
        By default, ``None``.
    num_link_scores_to_check_per_page : int, default=4
        Number of top-scoring links to visit per page.
        By default, ``4``.
    max_urls : int, default=100
        Max number of URLs to check from the website before terminating
        the search. By default, ``100``.
    pb_jurisdiction_name : str, optional
        Optional jurisdiction name to use to update progress bar, if
        it's being used. By default, ``None``.
    timeout_seconds : float, default=3600
        Maximum number of seconds to allow for the crawl before timing
        out. By default, ``3600`` (1 hour).
    url_ignore_substrings : iterable of str, optional
        URL parts that exclude matching crawl candidates. These are the
        same values used to filter search results. By default, ``None``.
    url_keep_substrings : iterable of str, optional
        URL parts that override crawl blacklist matches and are used for
        search result filtering. By default, ``None``.
    browser_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance limiting open browsers. By default, ``None``.
    max_depth : int, optional
        Maximum link depth to check, including the starting page. By
        default, ``None`` (unlimited).
    check_seed : bool, default=False
        Check the starting page as a candidate document, even when
        it is HTML. By default, ``False``.

    Returns
    -------
    out_docs : list
        List of BaseDocument instances containing potential ordinance
        information, or an empty list if no ordinance document was
        found.

    Notes
    -----
    Requires :class:`~compass.services.threaded.TempFileCache` service
    to be running.
    """

    async def _doc_heuristic(doc):  # ruff:ignore[unused-async]
        """Heuristic check for wind ordinance documents"""
        is_valid_document = heuristic.check(doc.text.lower())
        if is_valid_document and pb_jurisdiction_name:
            COMPASS_PB.update_compass_website_crawl_doc_found(
                pb_jurisdiction_name
            )
        return is_valid_document

    async def _crawl_hook(*__, **___):  # ruff:ignore[unused-async]
        """Update progress bar as pages are searched"""
        COMPASS_PB.update_compass_website_crawl_task(
            pb_jurisdiction_name, advance=1
        )

    file_loader_kwargs = file_loader_kwargs or {}
    file_loader_kwargs.update({"file_cache_coroutine": TempFileCache.call})

    crawler = COMPASSCrawler(
        validator=_doc_heuristic,
        url_scorer=COMPASSLinkScorer(keyword_points).score,
        file_loader_kwargs=file_loader_kwargs,
        num_link_scores_to_check_per_page=num_link_scores_to_check_per_page,
        already_visited=already_visited,
        max_pages=max_urls,
        url_ignore_substrings=url_ignore_substrings,
        url_keep_substrings=url_keep_substrings,
        browser_semaphore=browser_semaphore,
        max_depth=max_depth,
    )

    if pb_jurisdiction_name:
        COMPASS_PB.update_jurisdiction_task(
            pb_jurisdiction_name,
            description=f"Crawling (COMPASS) {website} for documents ...",
        )
        cpb = COMPASS_PB.compass_website_crawl_prog_bar(
            pb_jurisdiction_name, max_urls
        )
        ch = _crawl_hook
    else:
        cpb = AsyncExitStack()
        ch = None

    async with cpb:
        return await crawler.run(
            website,
            crawl_timeout_s=timeout_seconds,
            on_new_page_visit_hook=ch,
            check_seed=check_seed,
        )


async def download_prioritized_ordinances(workflow):
    """Search both engines and follow one queue per jurisdiction."""
    runtime = workflow.runtime
    templates = await workflow.extractor.search_engine_query_templates()
    options = dict(runtime.search_params.priority_search)
    num_search_results = options.pop("num_search_results", 10)
    found = await _priority_search(workflow, templates, num_search_results)
    seeds = _search_seeds(found.get("results", []))
    model = runtime.models[LLMTasks.DEFAULT]
    call_kwargs = dict(model.llm_call_kwargs)
    # Reasoning tokens count toward this cap. A long reasoning pass with
    # a small cap leaves no room for the answer and returns no content.
    call_kwargs.update(max_completion_tokens=16_000)
    caller = SchemaOutputLLMCaller(
        model.llm_service,
        usage_tracker=workflow.usage_tracker,
        **call_kwargs,
    )
    # The configured backend (ELM or Docling) reads the documents
    loader = COMPASSWebFileLoader(
        browser_semaphore=runtime.browser_semaphore,
        **runtime.file_loader_kwargs,
    )
    # Renders pages in a browser and keeps their HTML, so a page with
    # no readable text can still be searched for links and frames
    html_loader = AsyncWebFileLoader(
        browser_semaphore=runtime.browser_semaphore,
        keep_raw_html=True,
        **runtime.file_loader_kwargs,
    ).html_loader
    crawler = PriorityCrawler(
        caller,
        loader,
        COMPASSLocalFileLoader(**runtime.local_file_loader_kwargs),
        html_loader,
        {
            "technology": runtime.tech.replace("_", " "),
            "jurisdiction": workflow.jurisdiction.full_name,
            "as_of": date.today().isoformat(),
            "queries": found.get("queries", []),
        },
        url_filter=URLPartFilter(
            runtime.search_params.url_ignore_substrings,
            runtime.search_params.url_keep_substrings,
        ),
        **options,
    )
    docs = await crawler.run(seeds)
    for doc in docs:
        content = doc.attrs.pop("raw_pdf", doc.text)
        doc.attrs["cache_fn"] = await TempFileCache.call(doc, content)
    return docs


async def _priority_search(workflow, query_templates, num_urls):
    """Search results to start the crawl from

    The standard search is used, or the saved search results when the
    run has them.
    """
    params = workflow.runtime.search_params
    with event_step("collect.search_engine.priority.search"):
        if workflow.known_se_results is not None:
            found = workflow.known_se_results
            emit_event(
                "search_queries",
                queries=found.get("queries", []),
                source="saved search results",
            )
        else:
            found = await search_single_jurisdiction(
                query_templates,
                workflow.jurisdiction,
                num_urls,
                workflow.runtime.search_engine_semaphore,
                params.url_ignore_substrings,
                params.url_keep_substrings,
                simple=False,
                **params.se_kwargs,
            )
    return found


def _search_seeds(results):
    """Group search results by URL, leaving out those filtered away

    A result marked as a duplicate of a kept one is listed with it, so
    the seed shows every query and engine that found the page.
    """
    results = [result for result in results if result.get("url")]
    seeds = {
        sanitize_url(result["url"]): []
        for result in results
        if result.get("filtered_reason") is None
    }
    for result in results:
        sources = seeds.get(sanitize_url(result["url"]))
        if sources is not None and result.get("filtered_reason") in {
            None,
            "duplicate",
        }:
            sources.append(result)
    return [{"url": url, "sources": found} for url, found in seeds.items()]


async def download_jurisdiction_ordinance_using_search_engine(
    query_templates,
    jurisdiction,
    num_urls=5,
    simple_se_result_sort=False,
    file_loader_kwargs=None,
    search_semaphore=None,
    browser_semaphore=None,
    url_ignore_substrings=None,
    se_shard_out_dir=None,
    **kwargs,
):
    """Download the ordinance document(s) for a single jurisdiction

    Parameters
    ----------
    query_templates : sequence of str
        Query templates that will be formatted with the jurisdiction
        name before submission to the search engine.
    jurisdiction : Jurisdiction
        Location objects representing the jurisdiction.
    num_urls : int, optional
        Number of unique Google search result URL's to check for
        ordinance document. By default, ``5``.
    simple_se_result_sort : bool, default=False
        Flag indicating whether to use a simple top-n sort from the
        first search engine that gives results (``True``) or to apply a
        holistic link sorting based on all results from all search
        engines (``False``). By default, ``False``.
    file_loader_kwargs : dict, optional
        Dictionary of keyword-argument pairs to initialize
        :class:`elm.web.file_loader.AsyncWebFileLoader` with. If found,
        the "pw_launch_kwargs" key in these will also be used to
        initialize the
        :class:`elm.web.search.google.PlaywrightGoogleLinkSearch`
        used for the google URL search. By default, ``None``.
    search_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance that can be used to limit the number of
        playwright browsers used to submit search engine queries open
        concurrently. If this input is ``None``, the input from
        `browser_semaphore` will be used in its place (i.e. the searches
        and file downloads will be limited using the same semaphore).
        By default, ``None``.
    browser_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance that can be used to limit the number of
        playwright browsers used to download content from the web open
        concurrently. If ``None``, no limits are applied.
        By default, ``None``.
    url_ignore_substrings : list of str, optional
        URL substrings that should be excluded from search results.
        Substrings are applied case-insensitively. By default, ``None``.
    se_shard_out_dir : path-like, optional
        Directory where search engine shard results should be written.
        If ``None``, the results will not be written to disk.
        By default, ``None``.
    **kwargs
        Additional keyword arguments forwarded to
        :func:`elm.web.search.run.web_search_links_as_docs`. Common
        entries include ``usage_tracker`` for logging LLM usage and
        extra Playwright configuration.

    Returns
    -------
    list or None
        List of BaseDocument instances possibly containing ordinance
        information, or ``None`` if no ordinance document was found.

    Notes
    -----
    Requires :class:`~compass.services.threaded.TempFileCachePB`
    service to be running.
    """
    COMPASS_PB.update_jurisdiction_task(
        jurisdiction.full_name, description="Searching web..."
    )

    kwargs.update(file_loader_kwargs or {})
    kwargs.update({"file_cache_coroutine": TempFileCachePB.call})
    try:
        docs = await _docs_from_se_search(
            query_templates,
            num_urls=num_urls,
            search_semaphore=search_semaphore,
            browser_semaphore=browser_semaphore,
            url_ignore_substrings=url_ignore_substrings,
            jurisdiction=jurisdiction,
            simple_se_result_sort=simple_se_result_sort,
            se_shard_out_dir=se_shard_out_dir,
            **kwargs,
        )
    except KeyboardInterrupt:
        raise
    except Exception as e:
        msg = (
            "Encountered error of type %r while searching web for docs for %s:"
        )
        err_type = type(e)
        logger.exception(msg, err_type, jurisdiction.full_name)
        docs = []

    return docs


async def download_jurisdiction_ordinance_from_search_results(
    jurisdiction,
    known_search_results,
    file_loader_kwargs=None,
    browser_semaphore=None,
    se_shard_out_dir=None,
    **kwargs,
):
    """Download the ordinance document(s) for a single jurisdiction

    Parameters
    ----------
    jurisdiction : Jurisdiction
        Location objects representing the jurisdiction.
    known_search_results : dict
        Pre-run search results to download without querying search
        engines or reapplying URL filters and top-N.
    file_loader_kwargs : dict, optional
        Dictionary of keyword-argument pairs to initialize
        :class:`elm.web.file_loader.AsyncWebFileLoader` with. If found,
        the "pw_launch_kwargs" key in these will also be used to
        initialize the
        :class:`elm.web.search.google.PlaywrightGoogleLinkSearch`
        used for the google URL search. By default, ``None``.
    browser_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance that can be used to limit the number of
        playwright browsers used to download content from the web open
        concurrently. If ``None``, no limits are applied.
        By default, ``None``.
    se_shard_out_dir : path-like, optional
        Directory where search engine shard results should be written.
        If ``None``, the results will not be written to disk.
        By default, ``None``.
    **kwargs
        Additional keyword arguments forwarded to
        :func:`elm.web.search.run.web_search_links_as_docs`. Common
        entries include ``usage_tracker`` for logging LLM usage and
        extra Playwright configuration.

    Returns
    -------
    list or None
        List of BaseDocument instances possibly containing ordinance
        information, or ``None`` if no ordinance document was found.

    Notes
    -----
    Requires :class:`~compass.services.threaded.TempFileCachePB`
    service to be running.
    """
    COMPASS_PB.update_jurisdiction_task(
        jurisdiction.full_name, description="Downloading SE docs..."
    )

    kwargs.update(file_loader_kwargs or {})
    kwargs.update({"file_cache_coroutine": TempFileCachePB.call})
    try:
        docs = await _docs_from_search_results(
            known_search_results,
            browser_semaphore=browser_semaphore,
            jurisdiction=jurisdiction,
            se_shard_out_dir=se_shard_out_dir,
            **kwargs,
        )
    except KeyboardInterrupt:
        raise
    except Exception as e:
        msg = "Encountered error of type %r while downloading SE docs for %s:"
        err_type = type(e)
        logger.exception(msg, err_type, jurisdiction.full_name)
        docs = []

    return docs


async def filter_ordinance_docs(
    docs,
    jurisdiction,
    model_configs,
    heuristic,
    tech,
    text_collectors,
    usage_tracker=None,
):
    """Filter a list of documents to only those that contain ordinances

    Parameters
    ----------
    docs : sequence of BaseDocument
        Documents to screen for ordinance content.
    jurisdiction : Jurisdiction
        Location objects representing the jurisdiction.
    model_configs : dict
        Dictionary of LLMConfig instances. The "default" key provides
        a fallback for all tasks.
    heuristic : object
        Domain-specific heuristic implementing a ``check`` method to
        qualify ordinance content.
    tech : str
        Technology of interest (e.g. "solar", "wind", etc). This is
        used to set up some document validation decision trees.
    text_collectors : iterable
        Iterable of text collector classes to run during document
        parsing. Each class must implement the
        :class:`compass.plugin.interface.BaseTextCollector` interface.
        If the document already contains text collected by a given
        collector (i.e. the collector's ``OUT_LABEL`` is found in
        ``doc.attrs``), that collector will be skipped.
    usage_tracker : LLMUsageTracker, optional
        Optional tracker instance to monitor token usage during
        LLM calls. By default, ``None``.

    Returns
    -------
    list or None
        List of BaseDocument instances possibly containing ordinance
        information, or ``None`` if no ordinance document was found.

    Notes
    -----
    The function updates CLI progress bars to reflect each filtering
    phase and returns documents sorted by quality heuristics.
    """
    logger.info(
        "%d document(s) passed in to COMPASS filter for %s\n\t- %s",
        len(docs),
        jurisdiction.full_name,
        "\n\t- ".join(
            [doc.attrs.get("source", "Unknown source") for doc in docs]
        ),
    )

    COMPASS_PB.update_jurisdiction_task(
        jurisdiction.full_name,
        description="Checking files for correct jurisdiction...",
    )
    with event_step("filter.jurisdiction"):
        before = list(docs)
        docs = await _down_select_docs_correct_jurisdiction(
            docs,
            jurisdiction=jurisdiction,
            usage_tracker=usage_tracker,
            model_config=model_configs.get(
                LLMTasks.DOCUMENT_JURISDICTION_VALIDATION,
                model_configs[LLMTasks.DEFAULT],
            ),
        )
        _emit_filter_stage("jurisdiction", before, docs, _jurisdiction_result)
    sources_as_str = "\n\t- ".join(
        [doc.attrs.get("source", "Unknown source") for doc in docs]
    )
    logger.info(
        "%d document(s) remaining after jurisdiction filter for %s %s",
        len(docs),
        jurisdiction.full_name,
        f"\n\t- {sources_as_str}" if sources_as_str else "",
    )

    COMPASS_PB.update_jurisdiction_task(
        jurisdiction.full_name,
        description="Checking files for extraction-relevant text...",
    )
    with event_step("filter.relevance"):
        before = list(docs)
        docs = await filter_documents(
            docs,
            validation_coroutine=_contains_relevant_text,
            task_name=jurisdiction.full_name,
            model_configs=model_configs,
            heuristic=heuristic,
            tech=tech,
            text_collectors=text_collectors,
            usage_tracker=usage_tracker,
        )
        labels = [c.OUT_LABEL for c in text_collectors or [] if c is not None]
        _emit_filter_stage(
            "relevance",
            before,
            docs,
            lambda doc: _relevance_result(doc, labels),
        )
    if not docs:
        logger.info(
            "Did not find any potential ordinance documents for %s",
            jurisdiction.full_name,
        )
        return docs

    docs = _sort_final_ord_docs(docs)
    logger.info(
        "Found %d potential ordinance document(s) for %s\n\t- %s",
        len(docs),
        jurisdiction.full_name,
        "\n\t- ".join([str(doc) for doc in docs]),
    )
    return docs


def _emit_filter_stage(stage, before, after, describe):
    """Record which documents passed one filtering stage, and why"""
    kept = {id(doc) for doc in after or []}
    emit_event(
        "filter_stage",
        stage=stage,
        results=[
            {
                "source": doc.attrs.get("source"),
                "passed": id(doc) in kept,
                **describe(doc),
            }
            for doc in before
        ],
    )


def _jurisdiction_result(doc):
    """Jurisdiction-check details stored on a document"""
    return {
        "checked": doc.attrs.get("check_correct_jurisdiction", True),
        "score": doc.attrs.get(DTreeJurisdictionValidator.META_SCORE_KEY),
    }


def _relevance_result(doc, collector_labels):
    """Relevance-check details stored on a document"""
    return {
        "found_extraction_text": doc.attrs.get("found_any_extraction_text"),
        "date": doc.attrs.get("date"),
        "collected_characters": {
            label: len(doc.attrs.get(label) or "")
            for label in collector_labels
        },
    }


def _website_search_queries(jurisdiction):
    """Build search queries for the jurisdiction's official website"""
    name = jurisdiction.full_name_the_prefixed
    short_name = name.removeprefix("the ")
    return [
        f"{short_name} website".casefold().replace(",", ""),
        f"main website {name}".casefold().replace(",", ""),
    ]


def _normalize_website_candidates(urls):
    """Normalize website candidates to canonical root URLs"""
    seen = set()
    normalized_urls = []
    for url in urls:
        normalized_url = base_website_url(url)
        url_key = normalized_url.casefold()
        if url_key in seen:
            continue
        seen.add(url_key)
        normalized_urls.append(normalized_url)
    return normalized_urls


async def _docs_from_se_search(
    query_templates,
    num_urls,
    search_semaphore,
    browser_semaphore,
    url_ignore_substrings,
    jurisdiction,
    simple_se_result_sort,
    se_shard_out_dir,
    **kwargs,
):
    """Retrieve top ``N`` search results as document instances"""

    with event_step("collect.search_engine.search"):
        search_results = await search_single_jurisdiction(
            query_templates,
            jurisdiction,
            num_urls,
            search_semaphore,
            url_ignore_substrings,
            simple=simple_se_result_sort,
            **kwargs,
        )
    ranked_results = await _rank_search_results(
        search_results, jurisdiction, se_shard_out_dir
    )

    return await _docs_from_ranked_results(
        ranked_results, browser_semaphore, jurisdiction, **kwargs
    )


async def _docs_from_search_results(
    search_results, browser_semaphore, jurisdiction, se_shard_out_dir, **kwargs
):
    """Retrieve documents from search results"""
    ranked_results = await _rank_search_results(
        search_results, jurisdiction, se_shard_out_dir
    )
    return await _docs_from_ranked_results(
        ranked_results, browser_semaphore, jurisdiction, **kwargs
    )


async def _rank_search_results(search_results, jurisdiction, se_shard_out_dir):
    """Record search results and rank the URLs worth downloading"""
    if se_shard_out_dir is not None:
        await write_search_manifest_shard(
            se_shard_out_dir, search_results, jurisdiction
        )

    ranked_results = {
        res.get("url"): res
        for res in search_results["results"]
        if res.get("filtered_reason") is None and res.get("url") is not None
    }
    with event_step("collect.search_engine.select"):
        emit_event(
            "search_results",
            results=search_results["results"],
            error=search_results.get("error"),
        )
        emit_event("search_selected", urls=_ranked_urls(ranked_results))
    return ranked_results


async def _docs_from_ranked_results(
    ranked_results, browser_semaphore, jurisdiction, **kwargs
):
    """Download ranked search results as documents"""
    urls = _ranked_urls(ranked_results)
    emit_branch("collect.search_engine.has_urls", "yes" if urls else "no")
    if not urls:
        return []

    with event_step("collect.search_engine.download"):
        docs = await _docs_from_urls(
            urls, jurisdiction.full_name, browser_semaphore, **kwargs
        )
    return _add_se_metadata(docs, ranked_results)


def _ranked_urls(ranked_results):
    """URLs of ranked search results, best first"""
    return sorted(
        ranked_results,
        key=lambda url: ranked_results[url].get("overall_rank") or 1,
    )


async def _docs_from_urls(
    urls, jurisdiction_full_name, browser_semaphore, **kwargs
):
    """Load documents from a list of URLs using AsyncWebFileLoader"""
    logger.debug("Downloading documents for URLS: \n\t-%s", "\n\t-".join(urls))
    logger.trace(
        "kwargs for COMPASSWebFileLoader:\n%s",
        pprint.PrettyPrinter().pformat(kwargs),
    )
    file_loader = COMPASSWebFileLoader(
        browser_semaphore=browser_semaphore, **kwargs
    )

    COMPASS_PB.update_jurisdiction_task(
        jurisdiction_full_name, description="Downloading files..."
    )
    async with COMPASS_PB.file_download_prog_bar(
        jurisdiction_full_name, len(urls)
    ):
        return await load_docs(urls, file_loader)


async def _down_select_docs_correct_jurisdiction(
    docs, jurisdiction, usage_tracker, model_config
):
    """Remove documents that do not match the target jurisdiction"""
    exempt_docs, docs_to_check = [], []
    for doc in docs:
        exempt = not doc.attrs.get("check_correct_jurisdiction", True)
        with event_tags(
            document=doc.attrs.get("source"), check="jurisdiction"
        ):
            emit_branch(
                "filter.jurisdiction.exempt", "yes" if exempt else "no"
            )
        (exempt_docs if exempt else docs_to_check).append(doc)

    if not docs_to_check:
        return exempt_docs

    jurisdiction_validator = JurisdictionValidator(
        text_splitter=model_config.text_splitter,
        llm_service=model_config.llm_service,
        usage_tracker=usage_tracker,
        **model_config.llm_call_kwargs,
    )
    logger.debug("Validating documents for %r", jurisdiction)

    async def check(doc, **kwargs):
        with event_tags(
            document=doc.attrs.get("source"), check="jurisdiction"
        ):
            return await jurisdiction_validator.check(doc, **kwargs)

    checked_docs = await filter_documents(
        docs_to_check,
        validation_coroutine=check,
        jurisdiction=jurisdiction,
        task_name=jurisdiction.full_name,
    )
    return exempt_docs + checked_docs


async def _contains_relevant_text(
    doc, model_configs, usage_tracker=None, **kwargs
):
    """Determine whether a document contains ordinance information"""
    with event_tags(document=doc.attrs.get("source"), check="relevance"):
        return await _check_relevant_text(
            doc, model_configs, usage_tracker=usage_tracker, **kwargs
        )


async def _check_relevant_text(
    doc, model_configs, usage_tracker=None, **kwargs
):
    """Look for extraction text in a document, then parse its date"""
    model_config = model_configs.get(
        LLMTasks.DOCUMENT_CONTENT_VALIDATION,
        model_configs[LLMTasks.DEFAULT],
    )
    logger.debug(
        "Checking doc for ordinance info (source: %r)...",
        doc.attrs.get("source", "unknown"),
    )
    found_text = await check_for_relevant_text(
        doc,
        model_config=model_config,
        usage_tracker=usage_tracker,
        **kwargs,
    )
    doc.attrs["found_any_extraction_text"] = found_text
    emit_branch("filter.relevance.found", "yes" if found_text else "no")
    if found_text:
        logger.info(
            "Detected some relevant extraction text for document from "
            "source: %s ; parsing date...",
            doc.attrs.get("source", "Unknown"),
        )
        date_model_config = model_configs.get(
            LLMTasks.DATE_EXTRACTION, model_configs[LLMTasks.DEFAULT]
        )
        with event_step("filter.relevance.date"):
            doc = await extract_date(
                doc, date_model_config, usage_tracker=usage_tracker
            )
    else:
        logger.info(
            "Did not detect relevant extraction text for document from "
            "source: %s",
            doc.attrs.get("source", "Unknown"),
        )

    return found_text


async def _finalize_doc_sources(docs, final_afl):
    """Finalize documents returned by ELMWebsiteCrawler

    crawl4ai can surface PDF URLs containing raw spaces (e.g. filenames
    like "Land Use Code.pdf").  These fail when the file loader issues
    an HTTP request because spaces are invalid in a URL path.  This
    function percent-encodes each document's ``source`` attribute
    in-place so that all downstream consumers receive a valid URL.
    """
    for doc in docs:
        source = doc.attrs.get("source")
        if source and " " in source:
            doc.attrs["source"] = sanitize_url(source)

    return await _reload_using_final_afl(docs, final_afl)


async def _reload_using_final_afl(docs, final_afl):
    """Reload documents using the final AsyncFileLoader"""
    out_docs = []
    for old_doc in docs:
        link = old_doc.attrs.get("source")
        if not link:
            out_docs.append(old_doc)
            continue

        try:
            doc = await final_afl.fetch(link)
            doc.attrs[_SCORE_KEY] = old_doc.attrs[_SCORE_KEY]
            out_docs.append(doc)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            msg = (
                "Encountered error of type %r while trying "
                "to fetch content from %s"
            )
            err_type = type(e)
            logger.exception(msg, err_type, link)
            out_docs.append(old_doc)

    return out_docs


def _sort_final_ord_docs(all_ord_docs):
    """Sort ordinance documents by desirability heuristics"""
    if not all_ord_docs:
        return None

    return sorted(all_ord_docs, key=_ord_doc_sorting_key, reverse=True)


def _ord_doc_sorting_key(doc):
    """Compute a composite sorting score for ordinance documents

    Documents with larger scores will be prioritized.
    """
    from_steps = doc.attrs.get("from_steps") or []
    num_collection_steps_found_doc = len(from_steps)
    best_step = _best_step(from_steps)
    most_confident_collection = -(doc.attrs.get(_COLLECTION_SCORE_KEY) or 0)
    no_date = (_NEG_INF, _NEG_INF, _NEG_INF)
    latest_year, latest_month, latest_day = doc.attrs.get("date") or no_date
    best_docs_from_website = doc.attrs.get(_SCORE_KEY, 0)
    prefer_pdf_files = is_pdf_doc(doc)
    highest_jurisdiction_score = doc.attrs.get(
        # If not present, URL check passed with confidence so we set
        # score to 1
        DTreeJurisdictionValidator.META_SCORE_KEY,
        1,
    )
    shortest_text_length = -1 * len(doc.text)
    return (
        latest_year or _NEG_INF,
        num_collection_steps_found_doc,
        best_step,
        most_confident_collection,
        best_docs_from_website,
        prefer_pdf_files,
        highest_jurisdiction_score,
        shortest_text_length,
        latest_month or _NEG_INF,
        latest_day or _NEG_INF,
    )


def _best_step(from_steps):
    """Get the best step that led to finding a document"""
    if not from_steps:
        return 0

    return max(
        COMPASSDocumentCollectionStep(step).priority for step in from_steps
    )


def _add_se_metadata(docs, ranked_results):
    """Add search engine metadata to documents"""
    for doc in docs:
        result = ranked_results.get(doc.attrs.get("source"))
        if result is None:
            doc.attrs[_COLLECTION_SCORE_KEY] = None
            continue

        doc.attrs[_COLLECTION_SCORE_KEY] = result.get("overall_rank") or 1
        if "search_engines" in result:
            doc.attrs["search_engines"] = list(result["search_engines"])

    return docs
