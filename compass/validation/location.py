"""COMPASS Ordinance Location Validation logic

These are primarily used to validate that a legal document applies to a
particular location.
"""

import asyncio
import logging

from compass.llm.calling import (
    PLAIN_TEXT_INSTRUCTIONS,
    BaseLLMCaller,
    ChatLLMCaller,
    LLMCaller,
)
from compass.utilities.jurisdictions import jurisdiction_websites
from compass.common import setup_async_decision_tree, run_async_tree
from compass.validation.graphs import (
    setup_graph_correct_jurisdiction_type,
    setup_graph_correct_jurisdiction_from_url,
)
from compass.validation.utilities import step_based_threshold
from compass.web.file_loader import COMPASSWebFileLoader
from compass.utilities.url import normalize_domain
from compass.utilities.enums import LLMUsageCategory
from compass.utilities.parsing import raw_pages_from_doc
from compass.utilities.event_log import (
    emit_branch,
    emit_event,
    event_step,
    event_tags,
)


logger = logging.getLogger(__name__)


class DTreeURLJurisdictionValidator(BaseLLMCaller):
    """Validate whether a URL appears to target a jurisdiction"""

    SYSTEM_MESSAGE = (
        "You are an expert data analyst that examines URLs to determine if "
        "they contain information about jurisdictions. Only ever answer "
        "based on the information in the URL itself."
    )
    """System message for URL jurisdiction validation LLM calls"""

    def __init__(self, jurisdiction, **kwargs):
        """

        Parameters
        ----------
        jurisdiction : Jurisdiction
            Jurisdiction descriptor with the target location attributes.
        **kwargs
            Additional keyword arguments forwarded to
            :class:`~compass.llm.calling.BaseLLMCaller` for model
            selection, temperature, or tracing control.

        Notes
        -----
        The validator stores the input jurisdiction for subsequent URL
        checks; it does not perform any validation work during
        instantiation.
        """
        super().__init__(**kwargs)
        self.jurisdiction = jurisdiction

    async def check(self, url):
        """Determine whether the supplied URL targets the jurisdiction

        Parameters
        ----------
        url : str
            URL string to evaluate. Empty values short-circuit to
            ``False``.

        Returns
        -------
        bool
            ``True`` when the decision-tree evaluation finds all
            jurisdiction criteria satisfied, ``False`` otherwise.

        Raises
        ------
        compass.exceptions.COMPASSError
            Propagated if underlying LLM interactions fail while the
            caller has configured
            :class:`~compass.llm.calling.BaseLLMCaller` to raise.

        Notes
        -----
        The method delegates to an internal asynchronous decision tree
        backed by :class:`~compass.llm.calling.ChatLLMCaller`. The
        validator aggregates structured responses and only approves when
        each required attribute matches the target jurisdiction.
        """
        if not url:
            return False

        if self.matches_known_website(url):
            return True

        return await self.check_with_tree(url)

    def matches_known_website(self, url):
        """Whether the URL is on the jurisdiction's website on file

        A match is recorded as a ``jurisdiction_url_check`` event.

        Parameters
        ----------
        url : str
            URL string to evaluate.

        Returns
        -------
        bool
            ``True`` when the URL's domain is (or is a subdomain of) the
            jurisdiction's known website.
        """
        if not _url_matches_known_jurisdiction_website(url, self.jurisdiction):
            return False

        logger.debug(
            "Skipping URL jurisdiction LLM check for %s because its "
            "domain matches the canonical website for %s",
            url,
            self.jurisdiction,
        )
        emit_event(
            "jurisdiction_url_check",
            url=url,
            passed=True,
            method="domain matches the jurisdiction's website",
        )
        return True

    async def check_with_tree(self, url):
        """Ask the URL decision tree if the URL names the jurisdiction

        Parameters
        ----------
        url : str
            URL string to evaluate.

        Returns
        -------
        bool
            ``True`` when the decision tree finds every jurisdiction
            criterion satisfied, ``False`` otherwise.
        """
        chat_llm_caller = ChatLLMCaller(
            llm_service=self.llm_service,
            system_message=self.SYSTEM_MESSAGE,
            usage_tracker=self.usage_tracker,
            **self.kwargs,
        )
        tree = setup_async_decision_tree(
            setup_graph_correct_jurisdiction_from_url,
            usage_sub_label=LLMUsageCategory.URL_JURISDICTION_VALIDATION,
            jurisdiction=self.jurisdiction,
            url=url,
            chat_llm_caller=chat_llm_caller,
        )
        out = await run_async_tree(tree, response_as_json=True)
        passed = self._parse_output(out)
        emit_event(
            "jurisdiction_url_check",
            url=url,
            passed=passed,
            method="URL decision tree",
            answer=out,
        )
        return passed

    def _parse_output(self, props):  # ruff:ignore[unused-self]
        """Parse LLM response and return boolean validation result"""
        logger.debug(
            "Parsing URL jurisdiction validation output:\n\t%s", props
        )
        return len(props) > 0 and all(props.values())


class DTreeJurisdictionValidator(BaseLLMCaller):
    """Validate ordinance text against a target jurisdiction"""

    META_SCORE_KEY = "Jurisdiction Validation Score"
    """Key in doc.attrs where score is stored"""

    SYSTEM_MESSAGE = (
        "You are a legal expert assisting a user with determining the scope "
        "of applicability for their legal ordinance documents."
    )
    """System message for jurisdiction validation LLM calls"""

    def __init__(self, jurisdiction, **kwargs):
        """

        Parameters
        ----------
        jurisdiction : Jurisdiction
            Jurisdiction descriptor identifying expected applicability.
        **kwargs
            Additional keyword arguments forwarded to
            :class:`~compass.llm.calling.BaseLLMCaller` for configuring
            LLM temperature, timeout, or similar options.
        """
        super().__init__(**kwargs)
        self.jurisdiction = jurisdiction

    async def check(self, content):
        """Determine whether ordinance text matches the jurisdiction

        The decision tree checks jurisdiction type, state, and
        subdivision alignment.

        Parameters
        ----------
        content : str
            Plain-text ordinance content extracted from a document.

        Returns
        -------
        bool
            ``True`` when the decision tree concludes the ordinance is
            scoped to the configured jurisdiction, ``False`` otherwise.

        Raises
        ------
        compass.exceptions.COMPASSError
            Raised if the underlying LLM caller propagates an execution
            failure.

        Notes
        -----
        Empty content returns ``False`` without invoking the LLM.
        """
        if not content:
            return False

        chat_llm_caller = ChatLLMCaller(
            llm_service=self.llm_service,
            system_message=self.SYSTEM_MESSAGE,
            usage_tracker=self.usage_tracker,
            **self.kwargs,
        )
        tree = setup_async_decision_tree(
            setup_graph_correct_jurisdiction_type,
            usage_sub_label=LLMUsageCategory.DOCUMENT_JURISDICTION_VALIDATION,
            jurisdiction=self.jurisdiction,
            text=content,
            chat_llm_caller=chat_llm_caller,
        )
        out = await run_async_tree(tree, response_as_json=True)
        return self._parse_output(out)

    def _parse_output(self, props):  # ruff:ignore[unused-self]
        """Parse LLM response and return boolean validation result"""
        logger.debug(
            "Parsing county jurisdiction validation output:\n\t%s", props
        )
        return props.get("correct_jurisdiction")


class JurisdictionValidator:
    """Coordinate URL and text jurisdiction validation for documents

    Notes
    -----
    The validator stores the score threshold, optional text splitter,
    and keyword arguments so they can be reused across many documents
    without reconfiguration.
    """

    def __init__(self, score_thresh=None, text_splitter=None, **kwargs):
        """

        Parameters
        ----------
        score_thresh : float, optional
            Threshold applied to the weighted page vote. Documents at or
            above the threshold are considered jurisdiction matches. If
            ``None``, uses a custom threshold that caps at 0.8 for
            documents with a lot of content. Default is ``None``.
        text_splitter : LCTextSplitter, optional
            Optional splitter attached to documents lacking a
            ``text_splitter`` attribute so validators can iterate page
            content consistently. Default is ``None``.
        **kwargs
            Additional keyword arguments forwarded to
            :class:`~compass.llm.calling.BaseLLMCaller` and reused when
            instantiating subordinate validators.
        """
        self.user_input_score_threshold = score_thresh
        self.text_splitter = text_splitter
        self.kwargs = kwargs

    async def check(self, doc, jurisdiction):
        """Assess whether a document applies to the jurisdiction

        Parameters
        ----------
        doc : BaseDocument
            Document to evaluate.
        jurisdiction : Jurisdiction
            Target jurisdiction descriptor capturing the required
            location attributes.

        Returns
        -------
        bool
            ``True`` when either the URL or document text validation
            confirms jurisdiction alignment, ``False`` otherwise.

        Raises
        ------
        compass.exceptions.COMPASSError
            Propagated if subordinate validators encounter LLM caller
            errors.

        Notes
        -----
        The method temporarily overrides ``doc.text_splitter`` when a
        custom splitter is provided, ensuring the original splitter is
        restored after validation completes.

        Examples
        --------
        >>> validator = JurisdictionValidator()
        >>> await validator.check(document, jurisdiction)
        True
        """
        url = doc.attrs.get("source")
        if not url:
            emit_branch("filter.jurisdiction.domain", "no URL")
        elif await self._url_is_correct_jurisdiction(url, jurisdiction):
            return True

        logger.info("Validating document from source: %s", url or "Unknown")
        logger.debug("Checking for correct for jurisdiction...")
        jurisdiction_validator = DTreeJurisdictionValidator(
            jurisdiction, **self.kwargs
        )
        with event_step("filter.jurisdiction.pages"):
            return await _validator_check_for_doc(
                validator=jurisdiction_validator,
                doc=doc,
                score_thresh=self.user_input_score_threshold,
                text_splitter=self.text_splitter,
            )

    async def _url_is_correct_jurisdiction(self, url, jurisdiction):
        """Check the URL alone, recording which way each check went"""
        logger.debug("Checking URL (%s) for jurisdiction name...", url)
        url_validator = DTreeURLJurisdictionValidator(
            jurisdiction, **self.kwargs
        )
        with event_step("filter.jurisdiction.domain"):
            on_known_website = url_validator.matches_known_website(url)
        emit_branch(
            "filter.jurisdiction.domain", "yes" if on_known_website else "no"
        )
        if on_known_website:
            return True

        with event_step("filter.jurisdiction.url_tree"):
            passed = await url_validator.check_with_tree(url)
        emit_branch(
            "filter.jurisdiction.url_tree", "pass" if passed else "fail"
        )
        return passed


class JurisdictionWebsiteValidator:
    """Validate whether a website is the primary jurisdiction portal

    Notes
    -----
    The validator stores the initialization arguments so they can be
    reused across many documents without reconfiguration.
    """

    WEB_PAGE_CHECK_SYSTEM_MESSAGE = (
        "You are an expert data analyst that examines website text to "
        "determine if the website is the main website for a given "
        "jurisdiction. Only ever answer based on the information from the "
        "website itself. Do not treat affiliated but separate entities as "
        "the main jurisdiction website (i.e. such as school district "
        "websites, courthouse or court system websites, library websites, "
        "or other department and agency websites are **not** the main "
        f"website). {PLAIN_TEXT_INSTRUCTIONS}"
    )
    """System message for main jurisdiction website validation calls"""

    def __init__(
        self, browser_semaphore=None, file_loader_kwargs=None, **kwargs
    ):
        """

        Parameters
        ----------
        browser_semaphore : asyncio.Semaphore, optional
            Semaphore constraining concurrent Playwright usage.
            ``None`` applies no concurrency limit. Default is ``None``.
        file_loader_kwargs : dict, optional
            Keyword arguments passed to
            :class:`elm.web.file_loader.AsyncWebFileLoader`. Default is
            ``None``.
        **kwargs
            Additional keyword arguments cached for downstream LLM
            calls triggered during validation.
        """
        self.browser_semaphore = browser_semaphore
        self.file_loader_kwargs = file_loader_kwargs or {}
        self.kwargs = kwargs

    async def check(self, url, jurisdiction):
        """Determine whether a website serves as a jurisdiction's portal

        The validator first performs an inexpensive URL classification
        before downloading page content. Only when the URL fails the
        initial check does it fetch and inspect the page text using a
        generic LLM caller.

        Parameters
        ----------
        url : str
            URL to inspect. Empty values return ``False`` immediately.
        jurisdiction : Jurisdiction
            Target jurisdiction descriptor used to frame the validation
            prompts.

        Returns
        -------
        bool
            ``True`` when either the URL quick check or the full page
            evaluation indicates the site is the official main website
            for the jurisdiction.

        Raises
        ------
        compass.exceptions.COMPASSError
            Propagated from :class:`~compass.llm.calling.BaseLLMCaller`
            if configured to raise on LLM failures.

        Examples
        --------
        >>> validator = JurisdictionWebsiteValidator()
        >>> await validator.check("https://county.gov", jurisdiction)
        True
        """

        url_validator = DTreeURLJurisdictionValidator(
            jurisdiction, **self.kwargs
        )

        with event_step("collect.website.url_check"):
            url_is_correct_jurisdiction = await url_validator.check(url)
        emit_branch(
            "collect.website.url_check",
            "pass" if url_is_correct_jurisdiction else "fail",
        )
        if url_is_correct_jurisdiction:
            return True

        with event_step("collect.website.page_check"):
            is_main_website = await self._page_is_main_website(
                url, jurisdiction
            )
        emit_branch(
            "collect.website.page_check", "yes" if is_main_website else "no"
        )
        return is_main_website

    async def _page_is_main_website(self, url, jurisdiction):
        """Ask the LLM whether the page at `url` is the main website"""
        fl = COMPASSWebFileLoader(
            browser_semaphore=self.browser_semaphore,
            **self.file_loader_kwargs,
        )
        try:
            doc = await fl.fetch(url)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            msg = "Encountered error of type %r while trying to validate %s"
            err_type = type(e)
            logger.exception(msg, err_type, url)
            return False

        if doc.empty:
            return False

        prompt = (
            "Based on the website text below, is it reasonable to conclude "
            f"that this webpage is the **main** {jurisdiction.type} website "
            f"for {jurisdiction.full_name_the_prefixed}? "
            "Do not treat affiliated but separate entities as the main "
            "jurisdiction website. Examples of websites that should **not** "
            "be treated the main jurisdiction website include school "
            "district websites, courthouse or court system websites, "
            "library websites, and other department or agency websites. "
            "Please start your response with either 'Yes' or 'No' and briefly "
            "explain your answer."
            f'\n\n"""\n{doc.text}\n"""'
        )

        local_chat_llm_caller = LLMCaller(**self.kwargs)
        out = await local_chat_llm_caller.call(
            sys_msg=self.WEB_PAGE_CHECK_SYSTEM_MESSAGE,
            content=prompt,
            usage_sub_label=(
                LLMUsageCategory.JURISDICTION_MAIN_WEBSITE_VALIDATION
            ),
        )

        return out.casefold().startswith("yes")


async def _validator_check_for_doc(
    validator, doc, score_thresh, text_splitter=None, **kwargs
):
    """Apply a validator check to a doc's raw pages"""
    outer_task_name = asyncio.current_task().get_name()
    raw_pages = raw_pages_from_doc(doc, text_splitter)
    validation_checks = [
        asyncio.create_task(
            _check_page(validator, text, page, len(raw_pages), **kwargs),
            name=outer_task_name,
        )
        for page, text in enumerate(raw_pages, start=1)
    ]
    out = await asyncio.gather(*validation_checks)
    score, num_verdicts = _weighted_vote(
        out, raw_pages, doc.attrs.get("source", "Unknown")
    )
    if score_thresh is None:
        score_thresh = step_based_threshold(num_verdicts)

    doc.attrs[validator.META_SCORE_KEY] = score
    with event_step("filter.jurisdiction.vote"):
        emit_event(
            "jurisdiction_vote",
            validator=validator.META_SCORE_KEY,
            pages=[
                {
                    "page": page,
                    "characters": len(text),
                    "verdict": None if verdict is None else bool(verdict),
                }
                for page, (verdict, text) in enumerate(
                    zip(out, raw_pages, strict=True), start=1
                )
            ],
            score=score,
            threshold=score_thresh,
            passed=score >= score_thresh,
        )
    emit_branch(
        "filter.jurisdiction.vote",
        "pass" if score >= score_thresh else "fail",
        score=score,
        threshold=score_thresh,
    )
    logger.debug(
        "%s is %.2f for doc from source %s (Pass: %s; threshold: %.2f)",
        validator.META_SCORE_KEY,
        score,
        doc.attrs.get("source", "Unknown"),
        score >= score_thresh,
        score_thresh,
    )
    return score >= score_thresh


async def _check_page(validator, text, page, num_pages, **kwargs):
    """Check one page, tagging its events with the page number"""
    with (
        event_tags(page=page, pages=num_pages),
        event_step("filter.jurisdiction.pages.tree"),
    ):
        return await validator.check(text, **kwargs)


def _weighted_vote(out, raw_pages, doc_source):
    """Compute weighted average of responses based on text length"""
    if not raw_pages:
        return 0, 0

    total = weights = 0
    messages = [
        f"Validator weighted vote breakdown for doc from {doc_source} :"
    ]
    num_verdicts = 0
    for verdict, text in _iter_page_verdicts(out, raw_pages):
        weight = len(text)
        messages.append(f"\t- Weight={weight:,d}, Verdict={int(verdict)}")
        weights += weight
        total += verdict * weight
        num_verdicts += 1

    if len(messages) > 1:
        logger.debug("\n".join(messages))

    weights = max(weights, 1)
    return total / weights, num_verdicts


def _iter_page_verdicts(out, raw_pages):
    """Get only boolean verdicts from the output"""
    for verdict, text in zip(out, raw_pages, strict=True):
        if verdict is None:
            continue

        if isinstance(verdict, str):
            if verdict.casefold() == "yes":
                verdict = True  # ruff: ignore[redefined-for-or-with-target]
            elif verdict.lower() == "no":
                verdict = False  # ruff: ignore[redefined-for-or-with-target]
            else:
                continue

        yield verdict, text


def _url_matches_known_jurisdiction_website(url, jurisdiction):
    """Return whether URL domain matches canonical website"""
    known_website = _known_jurisdiction_website(jurisdiction)
    if not known_website:
        return False

    url_domain = normalize_domain(url)
    known_domain = normalize_domain(known_website)
    if not url_domain or not known_domain:
        return False

    return url_domain == known_domain or url_domain.endswith(
        f".{known_domain}"
    )


def _known_jurisdiction_website(jurisdiction):
    """Return a canonical website URL for a jurisdiction if available"""
    if jurisdiction.website_url:
        return jurisdiction.website_url
    return jurisdiction_websites().get(jurisdiction.code)
