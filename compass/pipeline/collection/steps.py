"""Fixed collection steps for the process pipeline"""

import logging
from abc import ABC, abstractmethod
from operator import itemgetter
from urllib.parse import urlsplit

from elm.web.document import HTMLDocument
from elm.web.utilities import get_redirected_url

from compass.scripts.download import (
    download_prioritized_ordinances,
    download_jurisdiction_ordinance_from_search_results,
    download_jurisdiction_ordinance_using_search_engine,
    download_jurisdiction_ordinances_from_website,
    download_jurisdiction_ordinances_from_website_compass_crawl,
    download_known_urls,
    find_jurisdiction_website,
    load_known_docs,
)
from compass.utilities.enums import COMPASSDocumentCollectionStep
from compass.utilities.event_log import (
    document_summary,
    emit_branch,
    emit_event,
    error_details,
    event_step,
)
from compass.utilities.parsing import is_pdf_doc
from compass.utilities.url import base_website_url
from compass.pb import COMPASS_PB


logger = logging.getLogger(__name__)


class CollectionStep(ABC):
    """Strategy base class for fixed collection steps"""

    @property
    @abstractmethod
    def STEP_NAME(self):  # ruff:ignore[non-lowercase-function-name]
        """Identifier for step (e.g. "known_local_docs")"""
        raise NotImplementedError

    @abstractmethod
    async def collect(self, workflow):
        """Collect documents for one step"""
        raise NotImplementedError


class KnownLocalDocumentsStep(CollectionStep):
    """Concrete Strategy for known local document collection"""

    STEP_NAME = COMPASSDocumentCollectionStep.KNOWN_LOCAL_DOCS
    """Identifier for step"""

    async def collect(self, workflow):  # ruff:ignore[unused-self]
        """Collect known local documents for this jurisdiction

        Parameters
        ----------
        workflow : compass.pipeline.jurisdiction.SingleJurisdictionRun
            The workflow for the jurisdiction being processed, which may
            or may not have user-supplied known local documents
            configured. If the workflow doesn't have any user-supplied
            known local documents, this function will return an empty
            list.

        Returns
        -------
        list
            List of documents loaded from the user-supplied known local
            document file paths, with user-supplied metadata attrs
            added.
        """
        if not workflow.known_local_docs:
            logger.debug(
                "%r processing had no known local docs configured",
                workflow.jurisdiction.full_name,
            )
            return []

        logger.debug(
            "Checking local docs for jurisdiction: %s",
            workflow.jurisdiction.full_name,
        )
        try:
            docs = await load_known_docs(
                workflow.jurisdiction,
                [info["source_fp"] for info in workflow.known_local_docs],
                local_file_loader_kwargs=(
                    workflow.runtime.local_file_loader_kwargs
                ),
            )
        except Exception:
            logger.exception(
                "Error loading known local documents for %s",
                workflow.jurisdiction.full_name,
            )
            return []

        return _add_known_doc_attrs_to_all_docs(
            docs, workflow.known_local_docs, key="source_fp"
        )


class KnownUrlDocumentsStep(CollectionStep):
    """Concrete Strategy for known URL document collection"""

    STEP_NAME = COMPASSDocumentCollectionStep.KNOWN_DOC_URLS
    """Identifier for step"""

    async def collect(self, workflow):  # ruff:ignore[unused-self]
        """Collect documents from known URL's for this jurisdiction

        Parameters
        ----------
        workflow : compass.pipeline.jurisdiction.SingleJurisdictionRun
            The workflow for the jurisdiction being processed, which may
            or may not have user-supplied known document URLs
            configured. If the workflow doesn't have any user-supplied
            known document URLs, this function will return an empty
            list.

        Returns
        -------
        list
            List of documents loaded from the user-supplied known URLs,
            with user-supplied metadata attrs added.
        """
        if not workflow.known_doc_urls:
            logger.debug(
                "%r processing had no known URLs configured",
                workflow.jurisdiction.full_name,
            )
            return []

        logger.debug(
            "Checking known URLs for jurisdiction: %s",
            workflow.jurisdiction.full_name,
        )
        try:
            docs = await download_known_urls(
                workflow.jurisdiction,
                [info["source"] for info in workflow.known_doc_urls],
                browser_semaphore=workflow.runtime.browser_semaphore,
                file_loader_kwargs=workflow.runtime.file_loader_kwargs,
            )
        except Exception:
            logger.exception(
                "Error loading known urls for %s",
                workflow.jurisdiction.full_name,
            )
            return []

        return _add_known_doc_attrs_to_all_docs(
            docs, workflow.known_doc_urls, key="source"
        )


class SearchEngineDocumentsStep(CollectionStep):
    """Concrete Strategy for search-engine document collection"""

    STEP_NAME = COMPASSDocumentCollectionStep.SEARCH_ENGINE
    """Identifier for step"""

    async def collect(self, workflow):  # ruff:ignore[unused-self]
        """Collect documents based on a search engine search

        Parameters
        ----------
        workflow : compass.pipeline.jurisdiction.SingleJurisdictionRun
            The workflow for the jurisdiction being processed, which may
            or may not have search engine document collection enabled.
            If search engine document collection is not enabled, this
            function will return an empty list.

        Returns
        -------
        list
            List of documents collected from search engine results, with
            jurisdiction verification enabled based on the workflow's
            configuration.
        """
        if not workflow.perform_se_search:
            logger.debug(
                "%r processing didn't have SE search enabled",
                workflow.jurisdiction.full_name,
            )
            return []

        logger.debug(
            "Collecting documents using a search engine for jurisdiction: %s",
            workflow.jurisdiction.full_name,
        )
        priority = workflow.runtime.search_params.priority_search is not None
        emit_branch("collect.search_engine.mode", "yes" if priority else "no")
        if priority:
            logger.info("Search path: LLM priority queue")
            try:
                with event_step("collect.search_engine.priority"):
                    return await download_prioritized_ordinances(workflow)
            except Exception as exc:
                logger.exception(
                    "Error collecting documents using priority search for %s",
                    workflow.jurisdiction.full_name,
                )
                with event_step("collect.search_engine.priority"):
                    emit_event("search_failed", **error_details(exc))
                return []
        logger.info("Search path: standard retrieval")
        try:
            if workflow.known_se_results is not None:
                docs = await _download_docs_using_se_results(workflow)
            else:
                docs = await _download_docs_using_se(workflow)
        except Exception as exc:
            logger.exception(
                "Error collecting documents using a search engine for %s",
                workflow.jurisdiction.full_name,
            )
            with event_step("collect.search_engine"):
                emit_event("search_failed", **error_details(exc))
            return []

        for doc in docs:
            doc.attrs["compass_crawl"] = False
            doc.attrs["check_correct_jurisdiction"] = True
        return docs


class SearchResultsCrawlStep(CollectionStep):
    """Crawl HTML pages discovered by the search-engine step"""

    STEP_NAME = COMPASSDocumentCollectionStep.SEARCH_RESULTS_CRAWL
    """Identifier for step"""

    async def collect(self, workflow):
        """Crawl the configured prefix of HTML search candidates"""
        if not workflow.perform_search_based_crawl:
            return []

        excluded = []

        candidates = _select_search_crawl_candidates(workflow, excluded)
        logger.debug("Search crawl exclusions: %s", excluded)
        logger.debug("Search crawl candidates: %s", candidates)

        with event_step("collect.search_results_crawl.seeds"):
            emit_event(
                "search_crawl_seeds",
                num_search_results_to_crawl=(
                    workflow.num_search_results_to_crawl
                ),
                seeds=candidates,
                excluded=excluded,
            )
        emit_branch(
            "collect.search_results_crawl.has_seeds",
            "yes" if candidates else "no",
        )
        return await _collect_crawl_docs(
            workflow, candidates, step_name=self.STEP_NAME
        )


class KnownCrawlSeedsStep(CollectionStep):
    """Crawl user-provided URLs independently"""

    STEP_NAME = COMPASSDocumentCollectionStep.KNOWN_CRAWL_SEEDS
    """Identifier for step"""

    async def collect(self, workflow):
        """Validate and crawl the known seeds for this jurisdiction"""
        if not workflow.known_crawl_seeds:
            return []

        excluded = []
        with event_step("collect.known_crawl_seeds.seeds"):
            candidates = _validate_known_crawl_candidates(workflow, excluded)
            emit_event(
                "known_crawl_seeds", seeds=candidates, excluded=excluded
            )

        for exclusion in excluded:
            logger.warning(
                "Skipping known crawl seed %r for %s: %s",
                exclusion["url"],
                workflow.jurisdiction.full_name,
                exclusion["reason"],
            )

        logger.debug("Seeded crawl candidates: %s", candidates)
        emit_branch(
            "collect.known_crawl_seeds.has_seeds",
            "yes" if candidates else "no",
        )
        return await _collect_crawl_docs(
            workflow, candidates, step_name=self.STEP_NAME, seed_kind="known"
        )


class ElmWebsiteCrawlStep(CollectionStep):
    """Concrete Strategy for ELM-based website crawling"""

    STEP_NAME = COMPASSDocumentCollectionStep.WEBSITE_SEARCH_ELM
    """Identifier for step"""

    async def collect(self, workflow):  # ruff:ignore[unused-self]
        """Collect documents based on an ELM website crawl

        Parameters
        ----------
        workflow : compass.pipeline.jurisdiction.SingleJurisdictionRun
            The workflow for the jurisdiction being processed, which may
            or may not have website search enabled. If website search is
            not enabled, this function will return an empty list. If
            website search is enabled but no jurisdiction website can be
            found or validated, this function will also return an empty
            list, but will first attempt to find and validate a
            jurisdiction website based on the workflow's configuration
            before giving up on website document collection for this
            jurisdiction. If website search is enabled and a
            jurisdiction website is found and validated (either from
            user input or through automatic search), this function will
            attempt to crawl the jurisdiction website for documents
            using ELM, and return a list of documents collected from the
            crawl. If any errors are encountered during the crawl, this
            function will log the error and return documents accepted
            before the crawl ended.

        Returns
        -------
        list
            List of documents collected from crawling the jurisdiction
            website using ELM, with jurisdiction verification enabled
            based on the workflow's configuration. If website search is
            not enabled or if no jurisdiction website can be found or
            validated, this will return an empty list.
        """

        if not workflow.perform_website_search:
            return []

        with event_step("collect.website_search_elm.website"):
            await _resolve_jurisdiction_website(workflow)
        if not workflow.jurisdiction_website:
            logger.debug(
                "No jurisdiction website found for %r; skipping "
                "ELM website document collection",
                workflow.jurisdiction.full_name,
            )
            return []

        crawl_timeout_s = (
            workflow.runtime.search_params.website_crawl_timeout_seconds
        )
        logger.debug(
            "Collecting documents using ELM web crawl for: %s",
            workflow.jurisdiction.full_name,
        )
        try:
            async with workflow.runtime.crawl_semaphore:
                with event_step("collect.website_search_elm.crawl"):
                    out = await download_jurisdiction_ordinances_from_website(
                        workflow.jurisdiction_website,
                        heuristic=await workflow.extractor.build_heuristic(),
                        keyword_points=(
                            await workflow.extractor.website_crawl_keywords()
                        ),
                        file_loader_kwargs=workflow.runtime.file_loader_kwargs,
                        pb_jurisdiction_name=workflow.jurisdiction.full_name,
                        return_c4ai_results=True,
                        timeout_seconds=crawl_timeout_s,
                    )
        except Exception:
            logger.exception(
                "Error collecting documents using ELM web crawl for %s",
                workflow.jurisdiction.full_name,
            )
            workflow.last_scrape_results = []
            return []

        docs, scrape_results = out
        logger.debug("Found the following docs with ELM crawl:\n%r", docs)

        workflow.last_scrape_results = scrape_results
        for doc in docs:
            doc.attrs["compass_crawl"] = False
            doc.attrs["check_correct_jurisdiction"] = True
        return docs


class CompassWebsiteCrawlStep(CollectionStep):
    """Concrete Strategy for COMPASS-based website crawling"""

    STEP_NAME = COMPASSDocumentCollectionStep.WEBSITE_SEARCH_COMPASS
    """Identifier for step"""

    async def collect(self, workflow):  # ruff:ignore[unused-self]
        """Collect documents based on a COMPASS website crawl

        Parameters
        ----------
        workflow : compass.pipeline.jurisdiction.SingleJurisdictionRun
            The workflow for the jurisdiction being processed, which may
            or may not have website search enabled. If website search is
            not enabled, this function will return an empty list. If
            website search is enabled but no jurisdiction website can be
            found or validated, this function will also return an empty
            list, but will first attempt to find and validate a
            jurisdiction website based on the workflow's configuration
            before giving up on website document collection for this
            jurisdiction. If website search is enabled and a
            jurisdiction website is found and validated (either from
            user input or through automatic search), this function will
            attempt to crawl the jurisdiction website for documents
            using COMPASS, and return a list of documents collected from
            the crawl. If any errors are encountered during the crawl,
            this function will log the error and return any documents
            accepted before the crawl ended.

        Returns
        -------
        list
            List of documents collected from crawling the jurisdiction
            website using COMPASS, with jurisdiction verification
            enabled based on the workflow's configuration. If website
            search is not enabled or if no jurisdiction website can be
            found or validated, this will return an empty list.
        """
        if not workflow.perform_website_search:
            return []

        with event_step("collect.website_search_compass.website"):
            await _resolve_jurisdiction_website(workflow)
        if not workflow.jurisdiction_website:
            logger.debug(
                "No jurisdiction website found for %r; skipping "
                "COMPASS website document collection",
                workflow.jurisdiction.full_name,
            )
            return []

        logger.debug(
            "Collecting documents using COMPASS web crawl for: %s",
            workflow.jurisdiction.full_name,
        )
        checked_urls = set()
        for scrape_result in workflow.last_scrape_results:
            checked_urls.update({sub_res.url for sub_res in scrape_result})

        crawl_timeout_s = (
            workflow.runtime.search_params.website_crawl_timeout_seconds
        )
        func = download_jurisdiction_ordinances_from_website_compass_crawl
        try:
            async with workflow.runtime.crawl_semaphore:
                with event_step("collect.website_search_compass.crawl"):
                    docs = await func(
                        workflow.jurisdiction_website,
                        heuristic=await workflow.extractor.build_heuristic(),
                        keyword_points=(
                            await workflow.extractor.website_crawl_keywords()
                        ),
                        file_loader_kwargs=workflow.runtime.file_loader_kwargs,
                        already_visited=checked_urls,
                        pb_jurisdiction_name=workflow.jurisdiction.full_name,
                        timeout_seconds=crawl_timeout_s,
                        url_ignore_substrings=(
                            workflow.runtime.search_params.url_ignore_substrings
                        ),
                        url_keep_substrings=(
                            workflow.runtime.search_params.url_keep_substrings
                        ),
                    )
        except Exception:
            logger.exception(
                "Error collecting documents using COMPASS web crawl for %s",
                workflow.jurisdiction.full_name,
            )
            return []

        logger.debug("Found the following docs with COMPASS crawl:\n%r", docs)
        for doc in docs:
            doc.attrs["compass_crawl"] = True
            doc.attrs["check_correct_jurisdiction"] = True
        return docs


def _select_search_crawl_candidates(workflow, excluded=None):
    """Select ranked HTML crawl seeds and record requested exclusions"""
    candidates = []
    for info in workflow.collection.de_duplicator.values():
        if COMPASSDocumentCollectionStep.SEARCH_ENGINE not in info.from_steps:
            continue

        attrs = info.doc.attrs
        rank = attrs.get("collection_step_rank")
        source = attrs.get("source")
        reason = _search_crawl_exclusion(
            info, rank, source, workflow, candidates
        )
        if reason:
            if excluded is not None:
                excluded.append(
                    {"url": source, "rank": rank, "reason": reason}
                )
            continue

        candidates.append(
            {
                "url": source,
                "overall_rank": rank,
                "search_engines": list(attrs.get("search_engines", [])),
                "doc_type": "html",
            }
        )
    return sorted(candidates, key=itemgetter("overall_rank"))


def _validate_known_crawl_candidates(workflow, excluded):
    """Select unique HTTP(S) seed URLs without preloading them"""
    candidates = []
    for url in workflow.known_crawl_seeds:
        reason = _source_based_crawl_exclusion(url, candidates)
        if reason:
            if excluded is not None:
                excluded.append({"url": url, "reason": reason})
            continue

        candidates.append({"url": url, "doc_type": "html"})
    return candidates


def _search_crawl_exclusion(info, rank, source, workflow, candidates):
    """Reason a search-engine document is not used as a crawl seed"""
    if _exceeds_rank_cutoff(rank, workflow):
        return "beyond rank cutoff"
    if not _is_html_page(info.doc):
        return "not an HTML page"
    return _source_based_crawl_exclusion(source, candidates)


def _source_based_crawl_exclusion(source, candidates):
    """Reason a source URL should be excluded from crawl candidates"""
    if source in {candidate["url"] for candidate in candidates}:
        return "duplicated url"
    if _is_local_filepath(source):
        return "local file"
    return None


def _exceeds_rank_cutoff(rank, workflow):
    """Check if the given rank exceeds the saved rank cutoff"""
    return rank is None or not 0 < rank <= workflow.num_search_results_to_crawl


def _is_html_page(doc):
    """Check if the given document represents an HTML page"""
    if is_pdf_doc(doc):
        return False

    return (
        isinstance(doc, HTMLDocument)
        or str(doc.attrs.get("doc_type", "")).casefold() == "html"
    )


def _is_local_filepath(source):
    """Check if the given source is a local file path"""
    parsed_source = urlsplit(str(source or ""))
    scheme_not_web = parsed_source.scheme not in {"http", "https"}
    return scheme_not_web or not parsed_source.netloc


async def _collect_crawl_docs(
    workflow, candidates, *, step_name, seed_kind="search"
):
    """Crawl independent seeds and merge results with seed provenance"""
    if not candidates:
        return []

    heuristic = await workflow.extractor.build_heuristic()
    keyword_points = await workflow.extractor.website_crawl_keywords()
    docs_by_source = {}
    for candidate in candidates:
        with event_step(f"collect.{step_name}.crawl"):
            docs = await _crawl_seed_and_record(
                workflow,
                candidate,
                heuristic,
                keyword_points,
                seed_kind=seed_kind,
            )
        if docs is not None:
            _merge_search_crawl_docs(
                docs_by_source, docs, candidate, seed_kind=seed_kind
            )

    docs = list(docs_by_source.values())
    for doc in docs:
        doc.attrs["compass_crawl"] = False
        doc.attrs["check_correct_jurisdiction"] = True
    return docs


async def _crawl_seed_and_record(
    workflow, candidate, heuristic, keyword_points, *, seed_kind="search"
):
    """Crawl one seed, recording how it finished

    Returns the documents found, or ``None`` if the crawl failed.
    """
    try:
        docs = await _crawl_search_candidate(
            workflow,
            candidate,
            heuristic,
            keyword_points,
            check_seed=seed_kind == "known",
        )
    except Exception as exc:
        logger.exception(
            "Error crawling %s seed %s", seed_kind, candidate.get("url")
        )
        emit_event(
            f"{seed_kind}_crawl_seed_finished",
            url=candidate.get("url"),
            **error_details(exc),
        )
        return None

    emit_event(
        f"{seed_kind}_crawl_seed_finished",
        url=candidate.get("url"),
        documents=[document_summary(doc) for doc in docs],
    )
    return docs


async def _download_docs_using_se(workflow):
    """Download documents using the search engine"""
    runtime = workflow.runtime
    query_templates = await workflow.extractor.search_engine_query_templates()
    return await download_jurisdiction_ordinance_using_search_engine(
        query_templates,
        workflow.jurisdiction,
        num_urls=runtime.search_params.num_urls_to_check_per_jurisdiction,
        simple_se_result_sort=runtime.search_params.simple_se_result_sort,
        se_shard_out_dir=runtime.dirs.se_shards,
        file_loader_kwargs=runtime.file_loader_kwargs,
        search_semaphore=runtime.search_engine_semaphore,
        browser_semaphore=runtime.browser_semaphore,
        url_ignore_substrings=runtime.search_params.url_ignore_substrings,
        url_keep_substrings=runtime.search_params.url_keep_substrings,
        **runtime.search_params.se_kwargs,
    )


async def _download_docs_using_se_results(workflow):
    """Download documents using known search results"""
    runtime = workflow.runtime
    return await download_jurisdiction_ordinance_from_search_results(
        workflow.jurisdiction,
        workflow.known_se_results,
        file_loader_kwargs=runtime.file_loader_kwargs,
        browser_semaphore=runtime.browser_semaphore,
        se_shard_out_dir=runtime.dirs.se_shards,
        **runtime.search_params.se_kwargs,
    )


async def _crawl_search_candidate(
    workflow, candidate, heuristic, keyword_points, *, check_seed
):
    """Crawl one seed URL for documents"""
    seed_url = candidate.get("url")
    if not seed_url:
        return []
    runtime = workflow.runtime
    search_params = runtime.search_params
    async with runtime.crawl_semaphore:
        crawl = download_jurisdiction_ordinances_from_website_compass_crawl
        return await crawl(
            seed_url,
            heuristic=heuristic,
            keyword_points=keyword_points,
            file_loader_kwargs=dict(runtime.file_loader_kwargs),
            pb_jurisdiction_name=workflow.jurisdiction.full_name,
            timeout_seconds=search_params.website_crawl_timeout_seconds,
            url_ignore_substrings=search_params.url_ignore_substrings,
            url_keep_substrings=search_params.url_keep_substrings,
            browser_semaphore=runtime.browser_semaphore,
            max_depth=search_params.search_results_crawl_depth,
            check_seed=check_seed,
        )


def _merge_search_crawl_docs(
    docs_by_source, docs, candidate, *, seed_kind="search"
):
    """Merge duplicate crawl docs while retaining each seed"""
    provenance = dict(candidate)
    seed_key = f"{seed_kind}_crawl_seeds"
    for doc in docs:
        source_seeds = doc.attrs.setdefault(seed_key, [])
        if provenance not in source_seeds:
            source_seeds.append(provenance)
        source_key = (
            doc.attrs.get("checksum")
            or doc.attrs.get("source")
            or doc.attrs.get("source_fp")
            or id(doc)
        )
        source_key = str(source_key)
        existing = docs_by_source.get(source_key)
        if existing is None:
            docs_by_source[source_key] = doc
            continue
        existing_seeds = existing.attrs.setdefault(seed_key, [])
        if provenance not in existing_seeds:
            existing_seeds.append(provenance)


async def _resolve_jurisdiction_website(workflow):
    """Try to set and resolve the website URL for this jurisdiction"""
    if workflow.jurisdiction_website:
        workflow.jurisdiction_website = await _resolve_base_website(
            workflow.jurisdiction_website
        )

    # only try to find a website if we don't have one and we have LLMs
    # we can use for validation
    if workflow.jurisdiction_website:
        emit_branch("collect.website.known", "yes")
        return
    if not workflow.runtime.models:
        emit_branch("collect.website.known", "no, and no LLM to check")
        return

    emit_branch("collect.website.known", "no")
    if website := await _find_jurisdiction_website_for_workflow(workflow):
        workflow.jurisdiction_website = await _resolve_base_website(website)


async def _resolve_base_website(website):
    """Get the base URL for a website, following redirects if needed"""
    try:
        website = await get_redirected_url(website, timeout=30, verify=False)
    except Exception:
        logger.exception("Error getting redirected URL for %s", website)
        return None
    return base_website_url(website)


async def _find_jurisdiction_website_for_workflow(workflow):
    """Search for the jurisdiction website"""
    COMPASS_PB.update_jurisdiction_task(
        workflow.jurisdiction.full_name,
        description="Searching for jurisdiction website...",
    )
    return await find_jurisdiction_website(
        workflow.jurisdiction,
        workflow.runtime.models,
        file_loader_kwargs=workflow.runtime.file_loader_kwargs_no_ocr,
        search_semaphore=workflow.runtime.search_engine_semaphore,
        browser_semaphore=workflow.runtime.browser_semaphore,
        usage_tracker=workflow.usage_tracker,
        url_ignore_substrings=(
            workflow.runtime.search_params.url_ignore_substrings
        ),
        **workflow.runtime.search_params.se_kwargs,
    )


def _add_known_doc_attrs_to_all_docs(docs, doc_infos, key):
    """Add user-defined document attrs to loaded docs"""
    for doc in docs:
        doc.attrs["check_correct_jurisdiction"] = False
        source_fp = doc.attrs.get(key)
        if not source_fp:
            continue
        _add_known_doc_attrs(doc, source_fp, doc_infos, key)
    return docs


def _add_known_doc_attrs(doc, source_fp, doc_infos, key):
    """Add user-defined attrs to one document"""
    for info in doc_infos:
        if str(info[key]) == str(source_fp):
            doc.attrs.update(info)
            return
