"""Jurisdiction-scoped process workflow"""

import logging
import time
from contextlib import asynccontextmanager
from functools import partial, cached_property

from compass.services.threaded import JurisdictionUpdater
from compass.utilities.io import normalize_output_stem
from compass.utilities.logs import LocationFileLog
from compass.utilities.event_log import (
    EventLog,
    emit_event,
    error_details,
    event_step,
    use_event_log,
)
from compass.utilities.workflow import load_workflow
from compass.pipeline.collection import DocumentCollection
from compass.pipeline import JurisdictionResult
from compass.pipeline.collection.persistence import (
    persist_documents,
    load_collected_docs,
    write_collection_manifest_shard,
    load_specific_collection_manifest_shard,
    reset_collection_manifest_shard,
)
from compass.pipeline.extraction import DocumentExtraction
from compass.pipeline.search import SearchEngineLinkCollection
from compass.pb import COMPASS_PB
from compass.exceptions import COMPASSPluginConfigurationError


logger = logging.getLogger(__name__)


class SingleJurisdictionRun:
    """Application service that orchestrates one jurisdiction run"""

    def __init__(  # ruff:ignore[too-many-parameters]
        self,
        runtime,
        jurisdiction,
        extractor,
        *,
        usage_tracker=None,
        known_local_docs=None,
        known_doc_urls=None,
        known_crawl_seeds=None,
        known_se_results=None,
        perform_se_search=True,
        perform_website_search=True,
        num_search_results_to_crawl=0,
    ):
        """

        Parameters
        ----------
        runtime : compass.pipeline.runtime.PipelineRuntime
            Runtime context containing shared services, concurrency
            controls, output directories, and request settings for the
            current pipeline run.
        jurisdiction : compass.utilities.jurisdictions.Jurisdiction
            Jurisdiction to process, including identifying metadata
            such as its full name, code, and website URL.
        extractor : compass.plugin.base.BaseExtractionPlugin
            Configured extraction plugin instance responsible for
            parsing collected documents and persisting structured
            output for this jurisdiction.
        usage_tracker : LLMUsageTracker, optional
            Optional tracker instance used to accumulate token usage
            and cost information for LLM calls made during the
            jurisdiction workflow. By default, ``None``.
        known_local_docs : list of dict, optional
            Optional local document descriptors that should be seeded
            into collection for this jurisdiction before any search or
            crawl steps are run. By default, ``None``.
        known_doc_urls : list of dict, optional
            Optional URL-based document descriptors that should be
            seeded into collection for this jurisdiction before any
            search or crawl steps are run. By default, ``None``.
        known_crawl_seeds : list of str, optional
            User-provided URLs to crawl independently for this
            jurisdiction, regardless of search or website discovery
            settings. By default, ``None``.
        known_se_results : list of dict, optional
            Optional search engine result descriptors that should be
            seeded into collection for this jurisdiction before any
            search or crawl steps are run. By default, ``None``.
        perform_se_search : bool, optional
            Whether search-engine-driven discovery should be performed
            for this jurisdiction. By default, ``True``.
        perform_website_search : bool, optional
            Whether website-specific search and crawl steps should be
            performed for this jurisdiction. By default, ``True``.
        num_search_results_to_crawl : int, default=0
            Number of ranked search results to inspect for HTML crawl
            seeds. PDF results count toward this limit but are not
            crawled. Zero disables the extra crawl. By default, ``0``.
        """
        self.runtime = runtime
        self.jurisdiction = jurisdiction
        self.extractor = extractor
        self.usage_tracker = usage_tracker
        self.known_local_docs = known_local_docs
        self.known_doc_urls = known_doc_urls
        self.known_crawl_seeds = known_crawl_seeds
        self.known_se_results = known_se_results
        self.perform_se_search = perform_se_search
        self.perform_website_search = perform_website_search
        self.num_search_results_to_crawl = num_search_results_to_crawl
        self.jurisdiction_website = jurisdiction.website_url
        self.last_scrape_results = []
        self.se_search = SearchEngineLinkCollection(self)
        self.collection = DocumentCollection(self)
        self.extraction = DocumentExtraction(self)

    @property
    def perform_search_based_crawl(self):
        """Determine if search-based crawl should be performed"""
        return self.perform_se_search and self.num_search_results_to_crawl > 0

    async def process(self):
        """Run process mode for one jurisdiction

        Returns
        -------
        compass.pipeline.data_classes.JurisdictionResult
            The result of running the jurisdiction, including any
            structured data found and related information.
        """
        start_time = time.perf_counter()
        extraction_context = None
        logger.info(
            "Kicking off processing for jurisdiction: %s (%s)",
            self.jurisdiction.full_name,
            self.jurisdiction.code,
        )
        try:
            extraction_context = await self.collection.execute(
                eager_extract=True
            )
        finally:
            await self.extractor.record_usage()
            await _record_jurisdiction_info(
                self.jurisdiction,
                extraction_context,
                start_time,
                self.usage_tracker,
            )
            logger.info(
                "Completed extraction for jurisdiction: %s",
                self.jurisdiction.full_name,
            )

        if extraction_context is None or isinstance(
            extraction_context, Exception
        ):
            return JurisdictionResult(jurisdiction=self.jurisdiction)

        return JurisdictionResult(
            jurisdiction=self.jurisdiction,
            ord_db_fp=extraction_context.attrs.get("ord_db_fp"),
        )

    async def search(self):
        """Run search-only mode for one jurisdiction

        Returns
        -------
        dict
            Ranked search results and jurisdiction metadata.
        """
        logger.info(
            "Kicking off search for jurisdiction: %s",
            self.jurisdiction.full_name,
        )
        query_templates = await self.extractor.search_engine_query_templates()
        search_results = await self.se_search.execute(query_templates)
        logger.info(
            "Completed search for jurisdiction: %s",
            self.jurisdiction.full_name,
        )
        return search_results

    async def collect(self):
        """Run collection mode for one jurisdiction

        Returns
        -------
        dict
            A dictionary containing collection information, including
            the jurisdiction's full name, county, state, subdivision,
            type, FIPS code, and a list of collected documents with
            their associated metadata.
        """
        logger.info(
            "Kicking off collection for jurisdiction: %s",
            self.jurisdiction.full_name,
        )

        collection_info = await self.collection.execute(eager_extract=False)

        logger.info(
            "Completed collection for jurisdiction: %s",
            self.jurisdiction.full_name,
        )
        return collection_info

    async def extract_from_collection_info(self, collection_info):
        """Run extraction mode for one jurisdiction

        Parameters
        ----------
        collection_info : dict
            Dictionary containing information about the collected
            documents for the jurisdiction, including the jurisdiction's
            full name, county, state, subdivision, type, FIPS code, and
            a list of collected documents with their associated
            metadata.

        Returns
        -------
        compass.pipeline.data_classes.JurisdictionResult
            The result of running the jurisdiction, including any
            structured data found and related information.
        """
        start_time = time.perf_counter()
        extraction_context = None
        logger.info(
            "Kicking off extraction for jurisdiction: %s",
            self.jurisdiction.full_name,
        )
        self.jurisdiction_website = collection_info.get("jurisdiction_website")
        try:
            COMPASS_PB.update_jurisdiction_task(
                self.jurisdiction.full_name,
                description="Loading pre-parsed documents...",
            )
            docs = await load_collected_docs(
                collection_info, task_name=self.jurisdiction.full_name
            )
            docs = [doc for doc in docs if doc is not None]
            extraction_context = await self.extraction.extract_from_docs(docs)
        finally:
            await self.extractor.record_usage()
            await _record_jurisdiction_info(
                self.jurisdiction,
                extraction_context,
                start_time,
                self.usage_tracker,
            )
            logger.info(
                "Completed extraction for jurisdiction: %s",
                self.jurisdiction.full_name,
            )

        if extraction_context is None or isinstance(
            extraction_context, Exception
        ):
            return JurisdictionResult(jurisdiction=self.jurisdiction)

        return JurisdictionResult(
            jurisdiction=self.jurisdiction,
            ord_db_fp=extraction_context.attrs.get("ord_db_fp"),
        )

    async def _run_with_logging_context(
        self, runner, *, error_action, fallback
    ):
        """Run one jurisdiction action under the shared outer context"""
        async with self.runtime.jurisdiction_semaphore:
            with COMPASS_PB.jurisdiction_prog_bar(self.jurisdiction.full_name):
                async with self._jurisdiction_logs(error_action):
                    return await self._run_and_record(
                        runner, error_action, fallback
                    )

    @asynccontextmanager
    async def _jurisdiction_logs(self, action):
        """Scope file and event logging to one jurisdiction action"""
        async with LocationFileLog(
            self.runtime.log_listener,
            self.runtime.dirs.logs,
            location=self.jurisdiction.full_name,
            level=self.runtime.log_level,
        ):
            with use_event_log(self._new_event_log(action)):
                yield

    def _new_event_log(self, action):
        """Open the jurisdiction's event log for one pipeline action

        Returns ``None`` when event logs are turned off
        (``keep_event_logs: false``). The log sits next to the
        jurisdiction's ``.log`` file and, like it, is added to by every
        step of a workflow run as separate search, collect, and extract
        steps.
        """
        if not self.runtime.keep_event_logs:
            return None
        stem = normalize_output_stem(f"{self.jurisdiction.full_name}_events")
        log = EventLog(self.runtime.dirs.logs / f"{stem}.jsonl")
        with event_step("start"):
            log.emit(
                "jurisdiction_started",
                action=action,
                jurisdiction=self.jurisdiction.full_name,
                code=str(self.jurisdiction.code),
                technology=self.runtime.tech,
            )
            if log.is_new:
                # The map of every possible path, for replaying this log
                log.emit("workflow_graph", **load_workflow())
        return log

    async def _run_and_record(self, runner, error_action, fallback):
        """Run one action, logging errors and recording the outcome"""
        try:
            result = await runner()
        except KeyboardInterrupt:
            raise
        except Exception as error:
            with event_step("finish"):
                emit_event(
                    "jurisdiction_finished",
                    **error_details(error),
                )
            msg = "Encountered error of type %r while %s %s:"
            err_type = type(error)
            logger.exception(
                msg, err_type, error_action, self.jurisdiction.full_name
            )
            if isinstance(error, COMPASSPluginConfigurationError):
                raise
            return fallback
        with event_step("finish"):
            emit_event(
                "jurisdiction_finished",
                ord_db_fp=(
                    str(getattr(result, "ord_db_fp", None) or "") or None
                ),
            )
        return result

    async def run_process_with_logging(self):
        """Run one jurisdiction under location-scoped logging

        Returns
        -------
        compass.pipeline.data_classes.JurisdictionResult
            The result of running the jurisdiction, including any
            structured data found and related information.
        """
        return await self._run_with_logging_context(
            self.process,
            error_action="processing",
            fallback=JurisdictionResult(jurisdiction=self.jurisdiction),
        )

    async def run_search_with_logging(self):
        """Search one jurisdiction under location-scoped logging

        Returns
        -------
        dict or None
            Ranked results, or ``None`` if the workflow failed.
        """
        return await self._run_with_logging_context(
            partial(self.search), error_action="searching", fallback=None
        )

    async def run_collection_with_logging(self):
        """Collect one jurisdiction under location-scoped logging

        Returns
        -------
        dict
            A dictionary containing collection information, including
            the jurisdiction's full name, county, state, subdivision,
            type, FIPS code, and a list of collected documents with
            their associated metadata.
        """
        return await self._run_with_logging_context(
            self.collect, error_action="collecting", fallback=None
        )

    async def run_extraction_with_logging(self, collection_info):
        """Extract one jurisdiction under location-scoped logging

        Parameters
        ----------
        collection_info : dict
            Dictionary containing information about the collected
            documents for the jurisdiction, including the jurisdiction's
            full name, county, state, subdivision, type, FIPS code, and
            a list of collected documents with their associated
            metadata.

        Returns
        -------
        compass.pipeline.data_classes.JurisdictionResult
            The result of running the jurisdiction, including any
            structured data found and related information.
        """
        return await self._run_with_logging_context(
            partial(self.extract_from_collection_info, collection_info),
            error_action="extracting",
            fallback=JurisdictionResult(jurisdiction=self.jurisdiction),
        )

    async def write_collection_shard_no_fail(self, docs, completed_steps):
        """Safely write a collection manifest shard

        Parameters
        ----------
        docs : dict
            Dictionary where values are documents obtained from the
            collection step.
        completed_steps : iterable of str
            Iterable of collection step names completed during
            collection.

        Returns
        -------
        dict
            A dictionary containing collection information, including
            the jurisdiction's full name, county, state, subdivision,
            type, FIPS code, and a list of collected documents with
            their associated metadata.

        Raises
        ------
        Exception
            If writing the collection manifest shard fails, the
            exception will be logged and no shard will be written.
        """
        collection_info = await persist_documents(
            self.jurisdiction,
            docs,
            completed_steps=completed_steps,
            relative_to=self._relative_to,
            jurisdiction_website=self.jurisdiction_website,
            num_search_results_to_crawl=self.num_search_results_to_crawl,
        )

        try:
            shard_fp = await write_collection_manifest_shard(
                self.runtime.dirs.jurisdiction_dbs, collection_info
            )
            logger.info(
                "Collection manifest shard for %s stored here: '%s'",
                self.jurisdiction.full_name,
                shard_fp,
            )
        except Exception:
            logger.exception(
                "Failed to write collection manifest shard for %s",
                self.jurisdiction.full_name,
            )

        return collection_info

    async def load_existing_collection_shard(self):
        """Load saved collection shard, if any

        Returns
        -------
        dict or None
            A dictionary containing collection information, including
            the jurisdiction's full name, county, state, subdivision,
            type, FIPS code, and a list of collected documents with
            their associated metadata, or ``None`` if no shard exists.
        """
        collection_info = await load_specific_collection_manifest_shard(
            self.runtime.dirs.jurisdiction_dbs, self.jurisdiction
        )
        if collection_info is not None:
            self.jurisdiction_website = collection_info.get(
                "jurisdiction_website", self.jurisdiction_website
            )
            logger.info(
                "Loaded collection from manifest shard for %s",
                self.jurisdiction.full_name,
            )
        return collection_info

    async def reset_collection_shard(self):
        """Reset this jurisdiction's collection checkpoint metadata

        Saved source and parsed files are not removed.
        """
        await reset_collection_manifest_shard(
            self.runtime.dirs.jurisdiction_dbs,
            self.runtime.dirs.out,
            self.jurisdiction,
        )

    @cached_property
    def _relative_to(self):
        """path-like: Dir to be the root of all relative paths | None"""
        return (
            self.runtime.dirs.out
            if self.runtime.request.output_settings.make_paths_relative
            else None
        )


async def _record_jurisdiction_info(
    jurisdiction, extraction_context, start_time, usage_tracker
):
    """Record final jurisdiction info"""

    seconds_elapsed = time.perf_counter() - start_time
    await JurisdictionUpdater.call(
        jurisdiction, extraction_context, seconds_elapsed, usage_tracker
    )
