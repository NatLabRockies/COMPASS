# """Calibration and command-line tests for function design lint."""

# import asyncio
# import importlib
# import json
# import runpy
# from contextlib import asynccontextmanager
# from pathlib import Path
# from textwrap import dedent
# from unittest.mock import AsyncMock, MagicMock, patch

# import pytest


# INLINE_SEARCH = """\
# async def search(self, path):
#     response = await self.request(path)
#     data = json.loads(response.text)
#     error = data.get("error", "")
#     if error:
#         error = error.replace(self.api_key, "[REDACTED]")
#         if response.status_code == 200 and "no results" in error.lower():
#             return data
#         raise RuntimeError(error)
#     return data
# """

# EXTRACTED_SEARCH = """\
# async def search(self, path):
#     response = await self.request(path)
#     data = json.loads(response.text)
#     self._raise_if_search_error(response, data)
#     return data

# def _raise_if_search_error(self, response, data):
#     error = self._redact_api_key_from_error(data)
#     if error and not _search_reported_no_results(response, error):
#         raise RuntimeError(error)

# def _redact_api_key_from_error(self, data):
#     return data.get("error", "").replace(self.api_key, "[REDACTED]")

# def _search_reported_no_results(response, error):
#     return response.status_code == 200 and "no results" in error.lower()
# """

# CLEAN = "CMP001: 0 | CMP002: 0 | CMP003: 0 | CMP004: 0"


# @pytest.fixture
# def cli(request, tmp_path, monkeypatch):
#     """Run the standalone entry point from an isolated working directory."""
#     script = request.config.rootpath / "support" / "lint" / "lint_design.py"
#     monkeypatch.chdir(tmp_path)
#     monkeypatch.syspath_prepend(str(script.parent))
#     return runpy.run_path(script)["main"]


# @pytest.fixture
# def scan(cli, capsys):
#     """Scan a source string and return the diagnostic lines."""

#     def run(source):
#         Path("sample.py").write_text(dedent(source).lstrip(), encoding="utf-8")
#         status = cli(["--simple-print", "sample.py"])
#         output = capsys.readouterr()
#         assert not output.err
#         *findings, totals = output.out.splitlines()
#         assert status == (1 if findings else 0)
#         if not findings:
#             assert totals == CLEAN
#         return findings

#     return run


# def test_search_abstraction(scan):
#     """Distinguish inline response handling from named helper calls."""
#     (finding,) = scan(INLINE_SEARCH)
#     assert finding.startswith("sample.py:4:5: CMP003 search ")
#     assert "lines 4-9" in finding
#     assert "data, response, self" in finding
#     assert "early return" in finding
#     assert not scan(EXTRACTED_SEARCH)


# @pytest.mark.parametrize("asynchronous", [False, True])
# def test_save_document(scan, asynchronous):
#     """Identify local inputs, temporaries and one result across calls."""
#     source = """
#         async def download_and_save(url):
#             response = await download(url)
#             filename = url.split("/")[-1]
#             directory = Path("output") / filename[:2]
#             directory.mkdir(parents=True, exist_ok=True)
#             destination = directory / filename
#             destination.write_bytes(response.content)
#             await register_document(destination)
#     """
#     if not asynchronous:
#         source = source.replace("async ", "").replace("await ", "")
#     (finding,) = scan(source)
#     assert finding.startswith("sample.py:3:5: CMP003 download_and_save ")
#     assert "lines 3-7" in finding
#     assert "inputs: response, url" in finding
#     assert "returning destination" in finding
#     assert "directory, filename" in finding
#     assert not scan("""
#         def download_and_save(url):
#             response = download(url)
#             destination = save_document(url, response)
#             register_document(destination)
#     """)


# def test_relative_abstraction(scan):
#     """Only suggest separating normalization from a larger workflow."""
#     (finding,) = scan("""
#         def register_user(request):
#             user = parse_user(request)
#             identifier = user.name.strip().casefold()
#             identifier = identifier.replace("-", "_")
#             identifier = re.sub("[^a-z0-9_]", "", identifier)
#             user.identifier = identifier.strip("_")
#             validate_user(user)
#             save_user(user)

#         def normalize_identifier(value):
#             value = value.strip().casefold()
#             value = value.replace("-", "_")
#             value = re.sub("[^a-z0-9_]", "", value)
#             return value.strip("_")
#     """)
#     assert finding.startswith("sample.py:3:5: CMP003 register_user ")
#     assert "lines 3-6" in finding
#     assert "inputs: user" in finding
#     assert "user.identifier" in finding


# def test_one_argument_from_related_values(scan):
#     """Treat values bundled into one argument as one logical result."""
#     (finding,) = scan("""
#         def find_website(jurisdiction):
#             name = jurisdiction.full_name
#             short = name.removeprefix("the ")
#             first = f"{short} website".casefold().replace(",", "")
#             second = f"main website {name}".casefold().replace(",", "")
#             with record_search():
#                 links = search(queries=[first, second])
#             return validate(links)
#     """)
#     assert finding.startswith("sample.py:2:5: CMP003 find_website ")
#     assert "inputs: jurisdiction" in finding
#     assert "returning [first, second]" in finding


# def test_payload_construction(scan):
#     """Distinguish inline payload preparation from a simple mapping."""
#     (finding,) = scan("""
#         def submit(request):
#             records = load_records(request)
#             rows = [row[1:] for row in records if row[0]]
#             by_id = {row[0]: row[1:] for row in rows}
#             payload = {"items": by_id, "count": len(by_id)}
#             return send(payload)

#         def forward(request):
#             records = load_records(request)
#             payload = {"items": records, "count": len(records)}
#             return send(payload)
#     """)
#     assert finding.startswith("sample.py:3:5: CMP003 submit ")
#     assert "inputs: records" in finding
#     assert "returning payload" in finding


# def test_method_consumes_result(scan):
#     """Keep the API request and later variable rebinding outside."""
#     (finding,) = scan("""
#         def submit(client):
#             data = client.read()
#             rows = [row[1:] for row in data if row[0]]
#             totals = [sum(row) for row in rows]
#             payload = {"largest": max(totals), "count": len(totals)}
#             response = client.send(payload)
#             rows = client.history()
#             return summarize(response, rows)
#     """)
#     assert finding.startswith("sample.py:3:5: CMP003 submit ")
#     assert "lines 3-5" in finding
#     assert "returning payload" in finding


# def test_only_workflow_calls_count(scan):
#     """A loop body and built-ins aren't separate orchestration steps."""
#     assert not scan("""
#         def summarize(records):
#             names = set()
#             for record in records:
#                 names.add(record.name)
#             label = describe(names)
#             normalized = label.strip().lower()
#             compact = normalized.replace(" ", "-")
#             title = f"{compact} summary"
#             return title
#     """)


# def test_avoid_unhelpful_extractions(scan):
#     """Reject unrelated, overly coupled or purely delegating steps."""
#     assert not scan("""
#         def publish(request):
#             record = read(request)
#             cleaned = normalize(record)
#             validated = validate(cleaned)
#             payload = serialize(validated)
#             return send(payload)

#         def compute(values):
#             total = sum(values)
#             mean = total / len(values)
#             deviations = [(value - mean) ** 2 for value in values]
#             variance = sum(deviations) / len(values)
#             return variance ** 0.5

#         def independent(request):
#             record = read(request)
#             first = record.name.strip().lower()
#             second = record.city.strip().lower()
#             third = record.region.strip().lower()
#             send(first, second, third)

#         def many_inputs(request, prefix, suffix, scale):
#             record = read(request)
#             first = prefix + record.name.lower()
#             second = first + suffix
#             third = second * scale
#             send(third)
#     """)


# @pytest.mark.parametrize(
#     "consumer",
#     ["send(first, second)", "send([first, second]); save(second)"],
# )
# def test_multiple_results(scan, consumer):
#     """Do not combine separate uses into an apparent single result."""
#     assert not scan(f"""
#         def publish(request):
#             record = read(request)
#             base = record.name.strip().lower()
#             first = base.replace(" ", "-")
#             second = base.replace(" ", "_")
#             {consumer}
#     """)


# def test_cohesive_operations(scan):
#     """Keep short title cleanup and single-purpose parsers inline."""
#     assert not scan("""
#         async def fetch_title(url):
#             doc = await fetch(url)
#             if doc.title:
#                 return doc.title.strip().casefold()

#         def parse_title(text):
#             if text:
#                 return text.strip().lower().replace("-", " ")

#         async def read_title(url):
#             doc = await fetch(url)
#             if doc.title:
#                 return doc.title.lstrip().rstrip()
#             if doc.subtitle:
#                 return doc.subtitle.lower()
#             else:
#                 return doc.caption.strip()
#     """)


# def test_inline_decision(scan):
#     """Suggest a named predicate for a decision that embeds transforms."""
#     (finding,) = scan("""
#         def authorize(user, resource):
#             if (
#                 user.status.strip().lower() in {"active", "enabled"}
#                 and resource.owner.split(":")[-1] == str(user.id)
#             ):
#                 grant_access(user, resource)
#     """)
#     assert finding.startswith("sample.py:2:5: CMP004 authorize ")
#     assert "lines 3-4" in finding
#     assert "named predicate" in finding


# def test_predicate_boundaries(scan):
#     """Require complex transformations and separate orchestration."""
#     assert not scan("""
#         def authorize(user, resource):
#             if user.is_active and user.has_permission(resource):
#                 grant_access(user, resource)
#             if authenticated(user) and ready(resource) and permitted(user):
#                 log_access(user)

#         def handle_file(path):
#             if path.lower().endswith(".pdf"):
#                 upload(path)

#         def valid(value):
#             if value.strip().lower().replace("-", "") in allowed:
#                 return True
#             return False

#         def process(items):
#             if len(items) != len(set(items)):
#                 reject(items)
#             if any(item[0] in blocked for item in items):
#                 reject(items)
#     """)


# def test_specific_predicate_over_block(scan):
#     """Report a complex decision once, even inside a validation block."""
#     (finding,) = scan("""
#         def process(request):
#             response = fetch(request)
#             data = decode(response)
#             error = data.get("error")
#             if error:
#                 error = error.strip()
#                 if error.lower().replace("-", "").strip() in allowed:
#                     return data
#                 raise ValueError(error)
#             return data
#     """)
#     assert finding.startswith("sample.py:7:9: CMP004 process ")


# def test_numeric_decision(scan):
#     """Recognize inline computations without string methods or awaits."""
#     (finding,) = scan("""
#         def schedule(samples, limit):
#             if (samples[-1] - samples[0]) / len(samples) > limit:
#                 reschedule(samples)
#     """)
#     assert finding.startswith("sample.py:2:5: CMP004 schedule ")


# def test_scope_boundaries(scan):
#     """Ignore definitions and definition-time expressions in callers."""
#     assert not scan("""
#         async def inspect_title():
#             text = await fetch()
#             if text:
#                 @register(text.strip().lower())
#                 def parse(default=text.strip().lower()):
#                     return text.strip().lower()
#                 class Parser:
#                     title = text.strip().lower()
#                 return lambda: text.strip().lower()

#         async def parse(text):
#             async def read():
#                 return await fetch()
#             if text:
#                 return text.strip().lower()
#     """)


# def test_qualified_names(scan):
#     """Include nested functions and async methods in name checks."""
#     findings = scan("""
#         class Client:
#             async def _get_value(self):
#                 def set_status(): pass
#             def __get__(self): pass
#             def setup(self): pass
#             def settings(self): pass
#             def forget(self): pass
#             def target(self): pass
#     """)
#     assert len(findings) == 2
#     assert findings[0].startswith("sample.py:2:5: CMP001 Client._get_value ")
#     assert findings[1].startswith(
#         "sample.py:3:9: CMP001 Client._get_value.set_status "
#     )


# @pytest.mark.parametrize("name", ["get", "set", "__set_flag"])
# def test_accessor_names(scan, name):
#     """Match bare accessor verbs and ignore leading underscores."""
#     (finding,) = scan(f"def {name}(): pass")
#     assert finding.startswith(f"sample.py:1:1: CMP001 {name} ")


# def test_first_excess_block(scan):
#     """Count async blocks and match, not individual cases or elifs."""
#     (finding,) = scan("""
#         async def stream(items):
#             async for item in items:
#                 async with item:
#                     match item.kind:
#                         case 1:
#                             pass
#                         case 2:
#                             if item.valid:
#                                 return item
#                             elif item.retry:
#                                 continue
#     """)
#     assert finding.startswith("sample.py:8:21: CMP002 stream ")


# def test_depth_resets(scan):
#     """Allow three levels, resetting depth for nested definitions."""
#     (finding,) = scan("""
#         def outer(items):
#             for item in items:
#                 try:
#                     item.run()
#                 except ValueError:
#                     if item.retry:
#                         continue
#                     elif item.valid:
#                         def inner():
#                             while item:
#                                 with item:
#                                     if item.valid:
#                                         for part in item: yield part
#     """)
#     assert finding.startswith("sample.py:13:33: CMP002 outer.inner ")


# def test_discovery_and_reporting(cli, capsys):
#     """Deduplicate paths, honor encoding, and never execute source."""
#     root = Path("compass")
#     root.mkdir()
#     (root / "_version.py").write_text("invalid syntax", encoding="utf-8")
#     (root / "ignore.txt").write_text("invalid syntax", encoding="utf-8")
#     (root / "last.py").write_bytes(
#         b"# coding: latin-1\nraise Exception('caf\xe9')\ndef _get_id(): pass"
#     )
#     package = root / "first"
#     package.mkdir()
#     (package / "example.py").write_text(
#         "def get(): pass\ndef set(): pass", encoding="utf-8"
#     )
#     assert cli(["--simple-print"]) == 1
#     output = capsys.readouterr().out
#     paths = ["compass/last.py", "compass", "compass/first"]
#     assert cli(["--simple-print", *paths]) == 1
#     assert capsys.readouterr().out == output
#     first, second, last, totals = output.splitlines()
#     assert first.startswith("compass/first/example.py:1:1: CMP001 get ")
#     assert second.startswith("compass/first/example.py:2:1: CMP001 set ")
#     assert last.startswith("compass/last.py:3:1: CMP001 _get_id ")
#     assert totals == "CMP001: 3 | CMP002: 0 | CMP003: 0 | CMP004: 0"


# def test_rich_report(cli, capsys, monkeypatch):
#     """Show actionable findings at narrow widths without losing code."""
#     monkeypatch.setenv("COLUMNS", "46")
#     Path("sample.py").write_text(
#         "class Client:\n    def get_value(self): return '[red]'\n",
#         encoding="utf-8",
#     )
#     assert cli(["sample.py"]) == 1
#     output = capsys.readouterr().out
#     assert "CMP001  Accessor-style name" in output
#     assert "sample.py:2:5" in output
#     assert "def get_value(self): return '[red]'" in output
#     assert "issue: Client.get_value" in output
#     assert "help: Name the specific action." in output
#     assert "1 finding in 1 file" in output and "CMP001: 1" in output
#     assert "CMP002" not in output


# def test_clean_report(cli, capsys):
#     """Keep a clean report short."""
#     Path("sample.py").write_text("def calculate(): pass", encoding="utf-8")
#     assert cli(["sample.py"]) == 0
#     assert capsys.readouterr().out.strip() == "All checks passed!"


# def test_clean_pr_report(cli, capsys):
#     """Don't ask for changes on a clean review."""
#     Path("sample.py").write_text("def calculate(): pass", encoding="utf-8")
#     assert cli(["--pr", "sample.py"]) == 0
#     output = capsys.readouterr().out
#     assert "No findings" in output and "Please address" not in output
#     with pytest.raises(SystemExit) as error:
#         cli(["--pr", "--simple-print", "sample.py"])
#     assert error.value.code == 2


# @pytest.mark.parametrize("path", ["missing", "empty", "bad.txt", "bad.py"])
# def test_broken_scan(cli, capsys, path):
#     """Distinguish bad input and syntax errors from a clean scan."""
#     Path("empty").mkdir()
#     Path("bad.txt").touch()
#     Path("bad.py").write_text("def broken(:", encoding="utf-8")
#     assert cli([path]) == 2
#     output = capsys.readouterr()
#     assert not output.out
#     assert path in output.err
#     if path == "bad.py":
#         assert "invalid syntax" in output.err


# def test_invalid_encoding(cli, capsys):
#     """Show the offending file rather than reporting a partial scan."""
#     Path("first.py").write_text("def get(): pass", encoding="utf-8")
#     Path("second.py").write_bytes(b"# coding: ascii\n# \xff")
#     assert cli(["."]) == 2
#     output = capsys.readouterr()
#     assert not output.out
#     assert "second.py" in output.err
#     assert "ascii" in output.err


# @pytest.fixture
# def review(cli, monkeypatch):
#     """Provide an offline structured caller and a non-sensitive config."""
#     module = importlib.import_module("lint_design_llm")
#     caller = AsyncMock()
#     caller.kwargs = {"timeout": 1}
#     caller.call.return_value = {"findings": []}

#     @asynccontextmanager
#     async def fake_caller(config_path):
#         assert config_path == Path("run.json5")
#         yield caller

#     monkeypatch.setattr(module, "_caller", fake_caller)
#     Path("run.json5").write_text('{model: "test"}', encoding="utf-8")
#     return caller.call


# def _suggestion(rule, **overrides):
#     return {
#         "rule": rule,
#         "start": 1,
#         "end": 2,
#         "evidence": "Specific evidence.",
#         "why": "Readability impact.",
#         "fix": "An actionable\nchange.",
#         **overrides,
#     }


# @pytest.mark.parametrize("rule", ["CMP005", "CMP006", "CMP007", "CMP008"])
# def test_semantic_review(cli, review, capsys, rule):
#     """Use one request for all four rules and keep the AST diagnostics."""
#     Path("sample.py").write_text("def get():\n    return 1", encoding="utf-8")
#     review.return_value = {"findings": [_suggestion(rule)]}
#     args = ["--simple-print", "--llm-config", "run.json5", "sample.py"]
#     assert cli(args) == 1
#     review.assert_awaited_once()
#     prompt, content, schema = review.await_args.args
#     assert all(f"CMP00{number}" in prompt for number in range(5, 9))
#     assert "1: def get():" in content
#     assert schema["json_schema"]["strict"]
#     static, semantic, totals = capsys.readouterr().out.splitlines()
#     assert "CMP001 get" in static
#     assert semantic == (
#         f"sample.py:1:1: {rule} get lines 1-2: Specific evidence. "
#         "Readability impact. Suggestion: An actionable change."
#     )
#     assert f"{rule}: 1" in totals


# def test_rich_semantic_review(cli, review, capsys):
#     """Separate the explanation and fix, treating model text literally."""
#     Path("sample.py").write_text("def get():\n    return 1", encoding="utf-8")
#     suggestion = _suggestion("CMP007", fix="Use [bold]a verb[/bold].")
#     review.return_value = {"findings": [suggestion]}
#     assert cli(["--llm-config", "run.json5", "sample.py"]) == 1
#     output = capsys.readouterr().out
#     assert output.index("CMP001") < output.index("CMP007")
#     assert "Misleading name" in output and "LLM" in output
#     assert "in get (lines 1-2)" in output
#     assert "why: Readability impact." in output
#     assert "help: Use [bold]a verb[/bold]." in output
#     assert "2 findings in 1 file" in output


# def test_pr_report(cli, review, capsys):
#     """Print all findings as Markdown, keeping progress off stdout."""
#     Path("sample.py").write_text("def get():\n    return 1", encoding="utf-8")
#     review.return_value = {"findings": [_suggestion("CMP007")]}
#     assert cli(["--pr", "--llm-config", "run.json5", "sample.py"]) == 1
#     output = capsys.readouterr()
#     report = output.out
#     assert report.startswith("## COMPASS design review")
#     assert "Please address each finding" in report
#     assert "local review, not CI" in report
#     assert report.count("- [ ]") == 2
#     assert report.index("CMP001") < report.index("CMP007")
#     assert "`get` starts with get/set." in report
#     assert "**Suggested fix:** Name the specific action." in report
#     assert "**CMP007 — Misleading name** (LLM)" in report
#     assert "`sample.py:1:1` (lines 1-2) in `get`" in report
#     assert "**Issue:** Specific evidence." in report
#     assert "**Why:** Readability impact." in report
#     assert "**Suggested fix:** An actionable change." in report
#     assert "LLM 1/1" in output.err and "LLM 1/1" not in report
#     assert "\x1b" not in report and "run.json5" not in report


# def test_partial_pr_report(cli, review, capsys):
#     """Identify static-only results when previewing or after failure."""
#     Path("sample.py").write_text("def get(): pass", encoding="utf-8")
#     args = ["--pr", "--llm-config", "run.json5", "sample.py"]
#     assert cli([*args, "--dry-run"]) == 1
#     preview = capsys.readouterr()
#     assert "no calls made" in preview.err and "LLM target" not in preview.out
#     assert "Static checks only" in preview.out and "CMP001" in preview.out
#     review.assert_not_awaited()
#     review.side_effect = RuntimeError("private information")
#     assert cli(args) == 2
#     assert capsys.readouterr().out == preview.out


# def test_helper_context(cli, review, capsys):
#     """Review clean functions too, with only directly used local helpers."""
#     Path("sample.py").write_text(
#         "class Cart:\n"
#         "    async def total(self):\n"
#         "        return rounded(self.prices())\n"
#         "    def prices(self): return [1]\n"
#         "def rounded(values): return round(sum(values))\n"
#         "def unrelated(): pass\n",
#         encoding="utf-8",
#     )
#     args = ["--simple-print", "--llm-config", "run.json5", "sample.py"]
#     assert cli(args) == 0
#     assert review.await_count == 4
#     content = review.await_args_list[0].args[1]
#     assert "Cart.total" in content
#     assert "def prices" in content and "def rounded" in content
#     assert "unrelated" not in content
#     assert capsys.readouterr().out.startswith(f"{CLEAN} | CMP005: 0")


# @pytest.mark.parametrize(
#     "response",
#     [
#         {},
#         {"findings": [_suggestion("CMP001")]},
#         {"findings": [_suggestion("CMP005", start=2, end=1)]},
#         {"findings": [_suggestion("CMP005", end=3)]},
#         {"findings": [_suggestion("CMP007", why=" ")]},
#         {"findings": [_suggestion("CMP008")] * 2},
#     ],
# )
# def test_invalid_semantic_response(cli, review, capsys, response):
#     """Never report a malformed or partial review as clean."""
#     Path("sample.py").write_text("def get():\n    return 1", encoding="utf-8")
#     review.return_value = response
#     assert cli(["--llm-config", "run.json5", "sample.py"]) == 2
#     output = capsys.readouterr()
#     assert "validating the response" in output.err
#     assert "CMP001" in output.out and "Static checks: 1 finding" in output.out


# def test_provider_failure(cli, review, capsys):
#     """Do not echo provider exceptions or treat them as a clean review."""
#     Path("sample.py").write_text("def work(): pass", encoding="utf-8")
#     review.side_effect = RuntimeError("private information")
#     assert cli(["--llm-config", "run.json5", "sample.py"]) == 2
#     output = capsys.readouterr()
#     assert "reviewing sample.py:1 work" in output.err
#     assert "private information" not in output.err
#     assert "No static findings." in output.out


# def test_preview_and_limit(cli, review, capsys):
#     """Preview the full scope and check limits before making requests."""
#     Path("compass").mkdir()
#     Path("compass/sample.py").write_text(
#         "def first(): pass\ndef second(): pass", encoding="utf-8"
#     )
#     args = ["--llm-config", "run.json5", "--all", "--max-functions", "1"]
#     assert cli([*args, "--dry-run"]) == 0
#     output = capsys.readouterr().out
#     assert "sample.py:2 second" in output and "2 functions" in output
#     assert "CMP005:" not in output
#     assert cli(args) == 2
#     assert "exceed --max-functions" in capsys.readouterr().err
#     review.assert_not_awaited()


# def test_diff_scope(cli, review, monkeypatch, capsys):
#     """Select changed decorators and deletion hunks without filtering AST."""
#     Path("compass").mkdir()
#     Path("compass/sample.py").write_text(
#         "def get(): pass\n@decorator\ndef changed(): pass\n"
#         "def shortened():\n    return 1\n",
#         encoding="utf-8",
#     )
#     git = MagicMock(
#         side_effect=[
#             "revision",
#             "base",
#             "compass/sample.py\0",
#             "@@ -2 +2 @@\n@@ -5 +4,0 @@\n",
#         ]
#     )
#     monkeypatch.setattr("lint_design_llm._git", git)
#     assert cli(["--llm-config", "run.json5"]) == 1
#     assert "HEAD^{commit}" in git.call_args_list[0].args
#     assert review.await_count == 2
#     assert "2: @decorator" in review.await_args_list[0].args[1]
#     assert "shortened" in review.await_args_list[1].args[1]
#     output = capsys.readouterr().out
#     assert "CMP001" in output and "CMP009" not in output


# @pytest.mark.parametrize(
#     "args",
#     [
#         ["--intent", "Fix the worker"],
#         ["--llm-config", "run.json5", "--intent", "  "],
#         ["--llm-config", "run.json5", "--intent", "Fix the worker", "--all"],
#     ],
# )
# def test_invalid_intent_options(cli, args):
#     """Require a goal, a model and diff scope for CMP009."""
#     with pytest.raises(SystemExit) as error:
#         cli(args)
#     assert error.value.code == 2


# @pytest.mark.parametrize("output_flag", ["--simple-print", "--pr"])
# def test_diff_review(cli, review, monkeypatch, capsys, output_flag):
#     """Add one scoped diff request without replacing function checks."""
#     Path("worker.py").write_text(
#         "def poll(): return 1\ndef unchanged(): pass\n", encoding="utf-8"
#     )
#     Path("settings.py").write_text(
#         "DELAY = 1\nRETRIES = 3\n", encoding="utf-8"
#     )
#     changes = {
#         "worker.py": "@@ -1 +1 @@\n-def poll(): pass\n+def poll(): return 1\n",
#         "settings.py": "--- a/settings.py\n+++ b/settings.py\n"
#         "@@ -0,0 +1,2 @@\n+DELAY = 1\n+RETRIES = 3\n",
#         "outside.py": "@@ -0,0 +1 @@\n+private = True\n",
#     }
#     diff = MagicMock(return_value=changes)
#     monkeypatch.setattr("lint_design_llm._changes", diff)
#     suggestion = {
#         "path": "settings.py",
#         "line": 2,
#         "evidence": "Adds retries.",
#         "why": "Retries change failure handling, not polling.",
#         "fix": "Keep only the delay.",
#     }
#     review.side_effect = [
#         {"findings": [_suggestion("CMP007", end=1)]},
#         {"findings": [suggestion]},
#     ]
#     args = [
#         output_flag,
#         "--llm-config",
#         "run.json5",
#         "--intent",
#         "Slow down polling",
#         "--diff",
#         "main",
#         "--max-functions",
#         "1",
#         "worker.py",
#         "settings.py",
#     ]
#     assert cli(args) == 1
#     diff.assert_called_once_with("main")
#     function, change = review.await_args_list
#     assert "Target: poll" in function.args[1]
#     prompt, content, schema = change.args
#     assert "CMP009" in prompt and schema["json_schema"]["strict"]
#     assert "Slow down polling" in content and "private" not in content
#     assert "File: worker.py" in content and "-def poll(): pass" in content
#     assert "File: settings.py" in content and "+2: RETRIES = 3" in content
#     output = capsys.readouterr().out
#     if output_flag == "--pr":
#         assert "**CMP009 — Unnecessary complexity (YAGNI)** (LLM)" in output
#         assert "`settings.py:2:1`" in output and "in `diff`" not in output
#         assert "**Why:** Retries change failure handling" in output
#         assert "**Suggested fix:** Keep only the delay." in output
#     else:
#         assert "settings.py:2:1: CMP009 diff Adds retries." in output
#         assert "Suggestion: Keep only the delay." in output
#         assert "CMP007: 1 | CMP008: 0 | CMP009: 1" in output


# def test_module_diff_preview(cli, review, monkeypatch, capsys):
#     """Review module additions, but never submit a deletion-only diff."""
#     Path("sample.py").write_text("DELAY = 1\n", encoding="utf-8")
#     changes = {"sample.py": "@@ -0,0 +1 @@\n+DELAY = 1\n"}
#     diff = MagicMock(return_value=changes)
#     monkeypatch.setattr("lint_design_llm._changes", diff)
#     args = ["--llm-config", "run.json5", "--intent", "Pause", "sample.py"]
#     assert cli([*args, "--dry-run"]) == 0
#     diff.assert_called_once_with("HEAD")
#     output = capsys.readouterr().out
#     assert "CMP009 diff: sample.py" in output
#     assert "0 functions, 1 diff" in output
#     changes["sample.py"] = "@@ -2 +1,0 @@\n-RETRIES = 3\n"
#     assert cli(args) == 0
#     review.assert_not_awaited()


# @pytest.mark.parametrize("path, line", [("other.py", 1), ("sample.py", 2)])
# def test_invalid_diff_location(cli, review, monkeypatch, capsys, path, line):
#     """Reject unselected files and deletion anchors."""
#     Path("sample.py").write_text("DELAY = 1\nVALUE = 2\n", encoding="utf-8")
#     patch = "@@ -0,0 +1 @@\n+DELAY = 1\n@@ -2 +2,0 @@\n-RETRIES = 3\n"
#     monkeypatch.setattr(
#         "lint_design_llm._changes", lambda _ref: {"sample.py": patch}
#     )
#     review.return_value = {
#         "findings": [
#             {
#                 "path": path,
#                 "line": line,
#                 "evidence": "Extra",
#                 "why": "Cost",
#                 "fix": "Remove",
#             }
#         ]
#     }
#     args = ["--llm-config", "run.json5", "--intent", "Pause", "sample.py"]
#     assert cli(args) == 2
#     output = capsys.readouterr()
#     assert "validating the response for CMP009" in output.err
#     assert "CMP009:" not in output.out


# @pytest.mark.parametrize("task", ["code_review", "default"])
# def test_compass_review_config(cli, capsys, task):
#     """Reuse inherited run settings and prefer a dedicated review model."""
#     Path("sample.py").write_text("def count(): pass", encoding="utf-8")
#     fallback = '{name: "default-model"}, ' if task == "code_review" else ""
#     Path("base.json5").write_text(
#         f'{{model: [{fallback}{{name: "review-model", tasks: "{task}", '
#         'client_type: "openai", '
#         'llm_call_kwargs: {seed: 7}}], unrelated: "private"}',
#         encoding="utf-8",
#     )
#     Path("run.json5").write_text(
#         '{inherit_from: "base.json5"}', encoding="utf-8"
#     )
#     client = MagicMock()
#     create = client.chat.completions.create = AsyncMock()
#     response = create.return_value = MagicMock()
#     response.choices[0].message.content = '{"findings": []}'
#     response.usage.prompt_tokens = 20
#     response.usage.completion_tokens = 5
#     with (
#         patch.dict(
#             "compass.llm.config.OpenAIConfig.SUPPORTED_CLIENTS",
#             {
#                 "openai": MagicMock(return_value=client),
#             },
#         ),
#         patch("compass.services.openai.count_tokens", return_value=20),
#     ):
#         assert cli(["--llm-config", "run.json5", "sample.py"]) == 0
#     create.assert_awaited_once()
#     request = create.await_args.kwargs
#     assert request["model"] == "review-model" and request["seed"] == 7
#     assert "private" not in str(request)
#     assert "20 input tokens, 5 output tokens" in capsys.readouterr().err


# @pytest.fixture
# def review_service(cli, monkeypatch):
#     """Use the COMPASS queue and token tracker without network access."""
#     module = importlib.import_module("compass.services.openai")
#     client = MagicMock()
#     client.chat.completions.create = AsyncMock()
#     service = module.OpenAIService(client, "review-model", rate_limit=40)
#     model = MagicMock(llm_service=service, llm_call_kwargs={"timeout": 2})
#     model.name = service.model_name
#     monkeypatch.setattr("lint_design_llm._model", lambda _path: model)
#     monkeypatch.setattr(module, "count_tokens", lambda *_: 20)
#     Path("run.json5").touch()
#     return model


# def test_concurrent_review(cli, review_service, capsys, patched_clock):
#     """Refill the token window without waiting for earlier responses."""
#     service = review_service.llm_service
#     started = []
#     third_started = asyncio.Event()

#     async def respond(messages, **kwargs):
#         content = messages[1]["content"]
#         name = content.splitlines()[0].removeprefix("Target: ")
#         started.append((name, service.timed_tracker.total))
#         if name == "second":
#             await asyncio.sleep(0)
#             patched_clock.advance(service.timed_tracker.max_seconds + 1)
#         if name == "third":
#             third_started.set()
#         else:
#             await third_started.wait()
#         response = MagicMock()
#         response.usage.prompt_tokens = 20
#         response.usage.completion_tokens = 2
#         line = int(content.splitlines()[1].split(":")[0])
#         finding = _suggestion("CMP007", start=line, end=line)
#         response.choices[0].message.content = json.dumps(
#             {"findings": [finding]}
#         )
#         return response

#     service.client.chat.completions.create.side_effect = respond
#     Path("sample.py").write_text(
#         "def first(): pass\ndef second(): pass\ndef third(): pass",
#         encoding="utf-8",
#     )
#     args = ["--simple-print", "--llm-config", "run.json5", "sample.py"]
#     assert cli(args) == 1
#     assert started == [("first", 20), ("second", 40), ("third", 20)]
#     output = capsys.readouterr()
#     assert "LLM 1/3: reviewed sample.py:3 third" in output.err
#     assert "3 requests, 60 input tokens, 6 output tokens" in output.err
#     assert [line.split()[2] for line in output.out.splitlines()[:-1]] == [
#         "first",
#         "second",
#         "third",
#     ]


# def test_failed_review_cancels_pending_work(cli, review_service, capsys):
#     """Stop outstanding calls and do not submit queued reviews on error."""
#     service = review_service.llm_service
#     second_started = asyncio.Event()
#     cancelled = asyncio.Event()

#     async def respond(messages, **kwargs):
#         if "Target: first" in messages[1]["content"]:
#             await second_started.wait()
#             raise RuntimeError("private information")
#         second_started.set()
#         try:
#             await asyncio.Future()
#         finally:
#             cancelled.set()

#     create = service.client.chat.completions.create
#     create.side_effect = respond
#     Path("sample.py").write_text(
#         "def first(): pass\ndef second(): pass\ndef third(): pass",
#         encoding="utf-8",
#     )
#     assert cli(["--llm-config", "run.json5", "sample.py"]) == 2
#     assert create.await_count == 2
#     assert cancelled.is_set()
#     output = capsys.readouterr()
#     assert "reviewing sample.py:1 first" in output.err
#     assert "private information" not in output.err
#     assert "CMP005" not in output.out


# def test_timeout_covers_retries(cli, capsys, review_service):
#     """Stop a slow provider even if its internal retry budget is larger."""
#     review_service.llm_call_kwargs["timeout"] = 0.01

#     async def slow_response(**kwargs):
#         await asyncio.sleep(5)

#     service = review_service.llm_service
#     service.client.chat.completions.create.side_effect = slow_response
#     Path("sample.py").write_text("def work(): pass", encoding="utf-8")
#     assert cli(["--llm-config", "run.json5", "sample.py"]) == 2
#     assert "TimeoutError" in capsys.readouterr().err


# if __name__ == "__main__":
#     pytest.main(["-q", "--show-capture=all", Path(__file__), "-rapP"])
