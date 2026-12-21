"""Base COMPASS utility functions"""

from pathlib import Path
from functools import cached_property


def title_preserving_caps(string):
    """Convert text to title case while keeping intentional capitals

    Parameters
    ----------
    string : str
        Input text that may already contain capitalized acronyms or
        proper nouns.

    Returns
    -------
    str
        Title-cased string in which words containing existing uppercase
        characters retain their capitalization.

    Examples
    --------
    >>> title_preserving_caps("NLR solar ordinance")
    'NLR Solar Ordinance'
    """
    return " ".join(map(_cap, string.split(" ")))


class Directories:
    """Encapsulate filesystem locations used by a COMPASS run

    The helper centralizes directory computations so downstream code
    can rely on fully resolved :class:`pathlib.Path` instances for
    logging, cleaned text, downloaded ordinances, and intermediate
    databases.

    Notes
    -----
    All provided paths are expanded to absolute form when the class is
    instantiated, guaranteeing consistent behavior across relative and
    user-expanded paths.
    """

    def __init__(
        self,
        out,
        logs=None,
        clean_files=None,
        ordinance_files=None,
        jurisdiction_dbs=None,
        save_se_shards=False,
        collect_only=False,
        search_only=False,
    ):
        """

        Parameters
        ----------
        out : path-like
            Output directory for COMPASS run.
        logs : path-like, optional
            Directory for storing logs. If not specified, defaults to
            ``out/logs``. By default, ``None``.
        clean_files : path-like, optional
            Directory for storing cleaned ordinance files. If not
            specified, defaults to ``out/cleaned_text``.
            By default, ``None``.
        ordinance_files : path-like, optional
            Directory for storing ordinance files. If not specified,
            defaults to ``out/ordinance_files``.
            By default, ``None``.
        jurisdiction_dbs : path-like, optional
            Directory for storing jurisdiction databases. If not
            specified, defaults to ``out/jurisdiction_dbs``.
            By default, ``None``
        save_se_shards : bool, default=False
            Create an ``out/se_results`` directory for search engine
            result shards. By default, ``False``.
        collect_only : bool, optional
            Flag indicating whether the run is a collection-only run. If
            ``True``, the default directories for cleaned text and
            ordinance files are changed to ``out/parsed_docs`` and
            ``out/source_docs``, respectively. By default, ``False``.
        search_only : bool, default=False
            Create only logs and search shards. By default, ``False``.
        """
        self.out = _full_path(out)
        self.logs = _full_path(logs) if logs else self.out / "logs"
        self._clean_files = clean_files
        self._ordinance_files = ordinance_files
        self._jurisdiction_dbs = jurisdiction_dbs
        self.se_shards = self.out / "se_results" if save_se_shards else None
        self.search_only = search_only
        self.collect_only = collect_only

    def __iter__(self):
        """Yield managed directory paths in canonical order

        Yields
        ------
        pathlib.Path
            Each of the managed directories in the following order:
            out, logs, clean_files, ordinance_files, jurisdiction_dbs.
            The search shard directory is included last when enabled.
        """
        yield self.out
        yield self.logs
        if not self.search_only:
            yield self.clean_files
            yield self.ordinance_files
            yield self.jurisdiction_dbs
        if self.se_shards is not None:
            yield self.se_shards

    @cached_property
    def clean_files(self):
        """path-like: Path to the cleaned text directory"""
        if self._clean_files:
            return _full_path(self._clean_files)

        return self.out / (
            "parsed_docs" if self.collect_only else "cleaned_text"
        )

    @cached_property
    def ordinance_files(self):
        """path-like: Path to the ordinance files directory"""
        if self._ordinance_files:
            return _full_path(self._ordinance_files)

        return self.out / (
            "source_docs" if self.collect_only else "ordinance_files"
        )

    @cached_property
    def jurisdiction_dbs(self):
        """path-like: Path to the jurisdiction db files directory"""
        if self._jurisdiction_dbs:
            return _full_path(self._jurisdiction_dbs)

        return self.out / (
            "manifest_shards" if self.collect_only else "jurisdiction_dbs"
        )

    def make_dirs(self):
        """Create the managed directories if they do not exist"""
        for folder in self:
            folder.mkdir(exist_ok=True, parents=True)


def _cap(word):
    """Capitalize the first character of ``word``; preserve the rest"""
    return "".join([word[0].upper(), word[1:]])


def _full_path(in_path):
    """Resolve an input path to an absolute :class:`pathlib.Path`"""
    return Path(in_path).expanduser().resolve()
