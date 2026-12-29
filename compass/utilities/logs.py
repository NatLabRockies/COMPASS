"""COMPASS Ordinance logging utilities

This module implements queued logging, mostly following this blog:"
https://www.zopatista.com/python/2019/05/11/asyncio-logging/
"""

import os
import sys
import time
import json
import copy
import asyncio
import logging
import threading
import contextlib
import multiprocessing
from pathlib import Path
from functools import partial, partialmethod
from logging.handlers import QueueHandler, QueueListener
from importlib.metadata import version, PackageNotFoundError

from compass import __version__
from compass.utilities.io import normalize_output_stem
from compass.exceptions import COMPASSValueError


COMPASS_DEBUG_LEVEL = int(os.environ.get("COMPASS_DEBUG_LEVEL", "0"))


class _LQ:
    """Logging queue descriptor"""

    def __get__(self, __, lq_class=None):
        lq_class.QUEUE = multiprocessing.get_context("spawn").Queue()
        return lq_class.QUEUE


class LQ:
    """Logging queue using lazy loading of multiprocessing queue

    Have to load it lazily so that multiprocessing context can still be
    set elsewhere in the code (e.g. in the CLI). If the queue is loaded
    at the module level, the multiprocessing context is set to "fork" by
    default on unix systems, which causes issues when the process pool
    executor is launched. By loading lazily, we can ensure that the
    multiprocessing context is set to "spawn" in the CLI before the
    queue is loaded. We intentionally use the ``spawn`` context so it
    matches COMPASS process pools, which recycle worker processes.
    """

    QUEUE = _LQ()
    """Logging queue instance"""


class NoLocationFilter(logging.Filter):
    """Filter that catches all records without a location attribute"""

    def filter(self, record):  # ruff:ignore[unused-self]
        """Filter logging record.

        Parameters
        ----------
        record : logging.LogRecord
            Log record containing the log message + default attributes.
            If the ``location`` attribute is missing or is a string in
            the form "Task-XX", the filter returns ``True`` (i.e. record
            is emitted).

        Returns
        -------
        bool
            If the record's ``location`` attribute is "missing".
        """
        record_location = getattr(record, "location", None)
        return (
            record_location is None
            or "Task-" in record_location
            or record_location == "main"
        )


class LocationFilter(logging.Filter):
    """Filter down to logs for a specific location"""

    def __init__(self, location):
        """

        Parameters
        ----------
        location : str
            Location identifier. For example, ``"El Paso Colorado"``.
        """
        self.location = location

    def filter(self, record):
        """Filter logging record

        Parameters
        ----------
        record : logging.LogRecord
            Log record containing the log message + default attributes.
            Must have a ``location`` attribute that is a string
            identifier, or this function will return ``False`` every
            time. The ``location`` identifier will be checked against
            the filter's location attribute to determine the output
            result.

        Returns
        -------
        bool
            If the record's ``location`` attribute matches the filter's
            ``location`` attribute.
        """
        record_location = getattr(record, "location", None)
        return record_location is not None and record_location == self.location


class AddLocationFilter(logging.Filter):
    """Filter that injects location information into the log record"""

    def filter(self, record):  # ruff:ignore[unused-self]
        """Add location to record

        Parameters
        ----------
        record : logging.LogRecord
            Log record containing the log message + default attributes.
            This filter will add the location bing processed as a
            ``location`` attribute. If the there is no current async
            task (or if the task name is of the form "Task-XX"), the
            filter sets the location to "main".

        Returns
        -------
        bool
            Always true since we want the record to be passed along with
            the additional attribute.
        """
        try:
            location = asyncio.current_task().get_name()
        except RuntimeError:
            location = ""

        if not location or "Task" in location:
            location = "main"

        record.location = location
        return True


class _LocalProcessQueueHandler(QueueHandler):
    """QueueHandler that works within a single process (locally)"""

    def emit(self, record):
        """Emit record with a location attribute

        Parameters
        ----------
        record : logging.LogRecord
            Log record containing the log message + default attributes.
        """
        try:
            self.enqueue(
                _prepare_mp_queue_safe_record(
                    record, self.formatter or logging.Formatter()
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # ruff:ignore[catch-exception-or-base-exception]
            self.handleError(record)


class _LogStream:
    """File-like object that forwards writes into a logger"""

    def __init__(self, logger, level):
        """

        Parameters
        ----------
        logger : logging.Logger
            Logger to emit redirected stream output to.
        level : int
            Logging level used for forwarded messages.
        """
        self.logger = logger
        self.level = level
        self._buffer = ""
        self.encoding = "utf-8"

    def write(self, message):
        """Forward complete lines to the configured logger"""
        if not message:
            return 0

        self._buffer += message
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line:
                self.logger.log(self.level, line)
        return len(message)

    def flush(self):
        """Flush any partial line buffered from the stream"""
        if self._buffer:
            self.logger.log(self.level, self._buffer)
            self._buffer = ""

    def isatty(self):  # ruff:ignore[unused-self]
        """bool: Redirected subprocess streams are never TTYs"""
        return False


class LogListener:
    """Class to listen to logging queue and write logs to files"""

    def __init__(self, logger_names, level="INFO"):
        """

        Parameters
        ----------
        logger_names : iterable
            An iterable of string, where each string is a logger name.
            The logger corresponding to each of the names will be
            equipped with a logging queue handler.
        level : str, optional
            Log level to set for each logger. By default, ``"INFO"``.
        """
        self.logger_names = logger_names
        self.level = level
        self._listener = None
        self._queue_handler = _LocalProcessQueueHandler(LQ.QUEUE)
        self._queue_handler.addFilter(AddLocationFilter())

    def _setup_listener(self):
        """Set up the queue listener"""
        if self._listener is not None:
            return
        self._listener = QueueListener(
            LQ.QUEUE,
            logging.NullHandler(),
            respect_handler_level=True,
        )
        self._listener.handlers = list(self._listener.handlers)

    def _add_queue_handler_to_loggers(self):
        """Add a queue handler to each logger"""
        for logger_name in self.logger_names:
            logger = logging.getLogger(logger_name)
            logger.addHandler(self._queue_handler)
            logger.setLevel(self.level)

    def _remove_queue_handler_from_loggers(self):
        """Remove the queue handler from each logger"""
        for logger_name in self.logger_names:
            logging.getLogger(logger_name).removeHandler(self._queue_handler)

    def _remove_all_handlers_from_listener(self):
        """Remove all handlers still attached to listener"""
        if self._listener is None:
            return

        for handler in self._listener.handlers:
            handler.close()
        self._listener.handlers = []

    def __enter__(self):
        self._setup_listener()
        self._add_queue_handler_to_loggers()
        self._listener.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._listener.stop()
        self._remove_queue_handler_from_loggers()
        self._remove_all_handlers_from_listener()

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, tb):
        self.__exit__(exc_type, exc, tb)

    def addHandler(self, handler):  # ruff:ignore[non-lowercase-function-name]
        """Add a handler to the queue listener

        Logs that are sent to the queue will be emitted to the handler.

        Parameters
        ----------
        handler : logging.Handler
            Log handler to parse log records.
        """
        if handler not in self._listener.handlers:
            self._listener.handlers.append(handler)

    # ruff:ignore[non-lowercase-function-name]
    def removeHandler(self, handler):
        """Remove a handler from the queue listener

        Logs that are sent to the queue will no longer be emitted to the
        handler.

        Parameters
        ----------
        handler : logging.Handler
            Log handler to remove from queue listener.
        """
        if handler in self._listener.handlers:
            handler.close()
            self._listener.handlers.remove(handler)


class LocationFileLog:
    """Context manager to write logs for a location to a unique file"""

    TEXT_FORMATTER = logging.Formatter(
        fmt="[%(asctime)s] %(levelname)s: %(message)s"
    )
    """Formatter used for text logs"""

    ASYNC_EXIT_SLEEP_SECONDS = 3
    """Number of seconds to wait between async log flush checks"""

    def __init__(
        self, listener, log_dir, location, level="INFO", max_teardown_time=30
    ):
        """

        Parameters
        ----------
        listener : LogListener
            A listener instance. The file handler will be added to this
            listener.
        log_dir : path-like
            Path to output directory to contain log file.
        location : str
            Location identifier. For example, ``"El Paso Colorado"``.
            This string will become part of the file name, so it must
            contain only characters valid in a file name.
        level : str, optional
            Log level. By default, ``"INFO"``.
        max_teardown_time : int or float, default=30
            Max number of seconds to wait for logs to flush to file
            before unhooking the handler from the queue listener.
            By default, ``30``.
        """
        self.log_dir = Path(log_dir)
        self.location = location
        self.level = level
        self._handler = None
        self._exception_handler = None
        self._listener = listener
        self.max_teardown_time = max_teardown_time

    def _create_log_dir(self):
        """Create log output directory if it doesn't exist"""
        self.log_dir.mkdir(exist_ok=True, parents=True)

    def _setup_handler(self):
        """Setup the file handler for this location"""
        fn_stem = normalize_output_stem(self.location)
        self._handler = logging.FileHandler(
            self.log_dir / f"{fn_stem}.log", encoding="utf-8"
        )
        self._handler.setLevel(self.level)
        self._handler.addFilter(LocationFilter(self.location))
        self._handler.setFormatter(self.TEXT_FORMATTER)

    def _setup_exception_handler(self):
        """Setup file handler for tracking errors for this location"""
        fn_stem = normalize_output_stem(f"{self.location}_exceptions")
        self._exception_handler = _JsonExceptionFileHandler(
            self.log_dir / f"{fn_stem}.json", encoding="utf-8"
        )
        self._exception_handler.addFilter(LocationFilter(self.location))

    def _break_down_handler(self):
        """Tear down the file handler for this location"""
        if self._handler is None:
            return

        self._handler.close()
        self._handler = None

    def _break_down_exception_handler(self):
        """Tear down the exception file handler for this location"""
        if self._exception_handler is None:
            return

        self._exception_handler.close()
        self._exception_handler = None

    def _add_handler_to_listener(self):
        """Add the file handler to the queue listener"""
        if self._handler is None:
            msg = "Must set up handler before listener!"
            raise COMPASSValueError(msg)

        self._listener.addHandler(self._handler)

    def _add_exception_handler_to_listener(self):
        """Add the exception file handler to the queue listener"""
        if self._exception_handler is None:
            msg = "Must set up exception handler before listener!"
            raise COMPASSValueError(msg)

        self._listener.addHandler(self._exception_handler)

    def _remove_handler_from_listener(self):
        """Remove the file handler from the listener"""
        if self._handler is None:
            return

        self._listener.removeHandler(self._handler)

    def _remove_exception_handler_from_listener(self):
        """Remove the exception file handler from the listener"""
        if self._exception_handler is None:
            return

        self._listener.removeHandler(self._exception_handler)

    def __enter__(self):
        self._create_log_dir()
        self._setup_handler()
        self._setup_exception_handler()
        self._add_handler_to_listener()
        self._add_exception_handler_to_listener()

    def __exit__(self, exc_type, exc, tb):
        self._remove_exception_handler_from_listener()
        self._remove_handler_from_listener()
        self._break_down_exception_handler()
        self._break_down_handler()

    async def __aenter__(self):
        self.__enter__()

    async def __aexit__(self, exc_type, exc, tb):
        start_time = time.perf_counter()
        while (
            not LQ.QUEUE.empty()
            and (time.perf_counter() - start_time) < self.max_teardown_time
        ):
            await asyncio.sleep(self.ASYNC_EXIT_SLEEP_SECONDS)
        await asyncio.sleep(self.ASYNC_EXIT_SLEEP_SECONDS)  # Final recording
        self.__exit__(exc_type, exc, tb)


class ExceptionOnlyFilter(logging.Filter):
    """Filter to only pass through Exception logging (errors)"""

    # ruff:ignore[undocumented-public-method, unused-self]
    def filter(self, record):
        return bool(record.exc_info or getattr(record, "exc_type", None))


class _JsonFormatter(logging.Formatter):
    """Formatter that converts a record into a dictionary"""

    def format(self, record):
        exc_info, exc_text = _extract_exc_info_from_record(record)

        message = record.getMessage()
        # ruff:ignore[magic-value-comparison]
        if message and len(message) > 103:
            message = message[:103]

        return {
            "timestamp": self.formatTime(record),
            "message": message,
            "exc_text": exc_text,
            "filename": record.filename,
            "funcName": record.funcName,
            "taskName": record.taskName,
            "lineno": record.lineno,
            "exc_info": exc_info,
        }


class _JsonExceptionFileHandler(logging.Handler):
    """File handler that writes exception info to JSON file"""

    def __init__(self, filename, encoding="utf-8"):
        """

        Parameters
        ----------
        filename : path-like
            Path to file where JSON output on exceptions should be
            stored.
        encoding : str, default="utf-8"
            File read/write encoding. By default, ``"utf-8"``.
        """
        super().__init__()
        self.filename = Path(filename)
        self.encoding = encoding
        self._lock = threading.Lock()
        self._init_hooks()

    def _init_hooks(self):
        """Hooks to run in the initializer"""
        if not self.filename.exists():
            with (
                self._lock,
                self.filename.open("w", encoding=self.encoding) as f,
            ):
                json.dump({}, f, indent=4)

        self.addFilter(ExceptionOnlyFilter())
        self.setLevel(logging.ERROR)
        self.setFormatter(_JsonFormatter())

    def emit(self, record):
        """Log the specified logging record to a JSON file

        Parameters
        ----------
        record : logging.LogRecord
            A logging record containing log info.
        """
        module = record.module
        entry_dict = self.format(record)
        exc_info = entry_dict.pop("exc_info", None)

        with self._lock:
            records = self._read_existing_records()
            (
                records.setdefault(module, {})
                .setdefault(exc_info, [])
                .append(entry_dict)
            )
            try:
                serialized_exception_info = json.dumps(records, indent=4)
            except TypeError:
                return

            with self.filename.open("w", encoding=self.encoding) as f:
                f.write(serialized_exception_info)

    def _read_existing_records(self):
        """Get existing records from file"""
        with self.filename.open("r", encoding=self.encoding) as f:
            try:
                records = json.load(f)
            except json.JSONDecodeError:
                records = {}
        return records


class _DoclingLogPipe:
    """Queue-like object that sends log records through a connection"""

    def __init__(self, sender):
        self.sender = sender

    def put_nowait(self, record):
        """Send one prepared log record to the parent process"""
        with contextlib.suppress(BrokenPipeError, EOFError, OSError):
            self.sender.send(("log", record))


def log_versions(logger):
    """Log COMPASS and dependency package versions

    Parameters
    ----------
    logger : logging.Logger
        Logger object to log memory message to.
    """

    logger.info("Running COMPASS version %s", __version__)
    packages_to_log = [
        "NLR-ELM",
        "openai",
        "playwright",
        "playwright-stealth",
        "rebrowser-playwright",
        "camoufox",
        "pdftotext",
        "pytesseract",
        "langchain-text-splitters",
        "crawl4ai",
        "nltk",
        "networkx",
        "pandas",
        "numpy",
    ]
    for pkg in packages_to_log:
        logger.debug_to_file("- %s version: %s", pkg, _package_version(pkg))


def setup_logging_levels():
    """[NOT PUBLIC API] Setup COMPASS logging levels"""
    logging.TRACE = 5
    logging.addLevelName(logging.TRACE, "TRACE")
    logging.Logger.trace = partialmethod(logging.Logger.log, logging.TRACE)
    logging.trace = partial(logging.log, logging.TRACE)

    logging.DEBUG_TO_FILE = 9
    logging.addLevelName(logging.DEBUG_TO_FILE, "DEBUG_TO_FILE")
    logging.Logger.debug_to_file = partialmethod(
        logging.Logger.log, logging.DEBUG_TO_FILE
    )
    logging.debug_to_file = partial(logging.log, logging.DEBUG_TO_FILE)


def configure_subprocess_logging(logging_queue, user_initializer, initargs):
    """[NOT PUBLIC API] Route subprocess output through main queue"""
    queue_handler = QueueHandler(logging_queue)
    queue_handler.addFilter(AddLocationFilter())
    queue_handler.setFormatter(logging.Formatter("[%(name)s] %(message)s"))

    root_logger = logging.getLogger()
    root_logger.handlers = []
    root_logger.addHandler(queue_handler)  # root emits to queue handler
    root_logger.setLevel(logging.INFO)

    for lib in ("compass", "elm", "docling", "openai"):
        lib_logger = logging.getLogger(lib)
        lib_logger.handlers = []  # no handlers within subprocess
        lib_logger.propagate = True  # instead, propagate to root logger
        lib_logger.setLevel(logging.INFO)

    stdout_logger = logging.getLogger("compass.subprocess.stdout")
    stderr_logger = logging.getLogger("compass.subprocess.stderr")
    stdout_logger.setLevel(logging.INFO)
    stderr_logger.setLevel(logging.WARNING)
    sys.stdout = _LogStream(stdout_logger, logging.INFO)
    sys.stderr = _LogStream(stderr_logger, logging.WARNING)

    logging.getLogger("compass").info("Subprocess logging initialized")
    if user_initializer is not None:
        user_initializer(*initargs)


def configure_docling_subprocess_logging(sender):
    """[NOT PUBLIC API] Route docling subprocess output through main"""
    configure_subprocess_logging(_DoclingLogPipe(sender), None, ())


def _package_version(pkg_name):
    """Get the version string for a package"""
    try:
        return version(pkg_name)
    except PackageNotFoundError:
        return "not installed"


def _prepare_mp_queue_safe_record(record, formatter):
    """Prepare a multiprocessing queue-safe copy of a log record

    This resolves the formatted message eagerly, clears ``args`` to
    avoid transporting arbitrary objects through the queue, and
    converts ``exc_info`` into queue-safe exception fields before
    removing the raw traceback tuple.

    The main benefit is that queued logging keeps useful exception
    context (``exc_type``, ``exc_message``, and ``exc_text``)
    without trying to transport traceback state, which is fragile
    and can be difficult to serialize across queue boundaries.
    """
    prepared = copy.copy(record)  # don't break for other handlers
    prepared.message = prepared.getMessage()
    prepared.msg = prepared.message
    prepared.args = None

    if prepared.exc_info:
        exc_type, exc_value, __ = prepared.exc_info
        prepared.exc_type = getattr(exc_type, "__name__", None)
        msg = getattr(exc_value, "args", [None])
        if len(msg) > 0:
            prepared.exc_message = msg[0]
        else:
            prepared.exc_message = ""
        prepared.exc_text = formatter.formatException(prepared.exc_info)
        prepared.exc_info = None

    return prepared


def _extract_exc_info_from_record(record):
    """Extract exception info from a log record

    This method accounts for both standard and multiprocessing
    queue-safe versions of log- records
    """

    exc_info = record.exc_info

    if not exc_info:
        # Check for multiprocessing queue-safe exception info attributes
        exc_info = getattr(record, "exc_type", None)
        exc_text = getattr(record, "exc_message", None)
        return exc_info, exc_text

    try:
        exc_text = exc_info[1].args[0]
    except Exception:  # ruff:ignore[catch-exception-or-base-exception]
        exc_text = None

    try:
        exc_info = exc_info[0].__name__
    except Exception:  # ruff:ignore[catch-exception-or-base-exception]
        exc_info = None

    return exc_info, exc_text
