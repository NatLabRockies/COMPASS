"""Static design checks for redundant instance method parameters"""

import importlib
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import pytest


@pytest.fixture
def lint(request, monkeypatch, tmp_path):
    """Run the design CLI against a single source snippet"""
    monkeypatch.syspath_prepend(request.config.rootpath / "support" / "lint")
    cli = importlib.import_module("lint_design")
    path = tmp_path / "sample.py"

    def scan(source, output="--simple-print"):
        path.write_text(dedent(source), encoding="utf-8")
        return cli.main([output, str(path)])

    return scan


def test_source_on_another_drive(lint, tmp_path, capsys):
    """Report the absolute source path when Windows drives differ"""
    error = ValueError("path is on mount 'C:', start on mount 'D:'")
    with patch("os.path.relpath", side_effect=error):
        status = lint("""\
            class Client:
                def run(self):
                    self.send(self.limit)

                def send(self, limit): pass
        """)
    assert status == 1
    source = (tmp_path / "sample.py").resolve().as_posix()
    assert f"{source}:5:20: CMP010 Client.send" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argument",
    ["self.limit", "limit=self.limit", "limit=self.limit and depth == 0"],
)
def test_redundant_instance_parameter(lint, capsys, argument):
    """Identify the redundant parameter on the receiving method"""
    status = lint(f"""\
        class Crawler:
            async def run(self, depth):
                await self.visit(depth, {argument})

            async def visit(self, depth, limit):
                return limit
    """)
    assert status == 1
    output = capsys.readouterr().out
    assert "sample.py:5:34: CMP010 Crawler.visit" in output
    assert "self.limit" in output
    assert "CMP010: 1" in output


def test_guarded_seed_parameter(lint, capsys):
    """Report the crawler's keyword-only flag in PR output"""
    status = lint(
        """\
        class Crawler:
            async def run(self, visit, depth):
                await self._visit_page(
                    visit, check_seed=self.check_seed and depth == 0
                )

            async def _visit_page(self, visit, *, check_seed):
                return check_seed
        """,
        "--pr",
    )
    assert status == 1
    output = capsys.readouterr().out
    assert "CMP010 — Redundant instance parameter" in output
    assert "self.check_seed" in output


def test_repeated_instance_input(lint, capsys):
    """Report renamed parameters once across positional and keyword calls"""
    status = lint("""\
        class Client:
            def run(self):
                self.send(self.limit)
                self.send(maximum=self.limit)

            def send(self, maximum): pass
    """)
    assert status == 1
    output = capsys.readouterr().out
    assert "self.limit" in output and "maximum" in output
    assert "CMP010: 1" in output


def test_distinct_method_inputs(lint, capsys):
    """Ignore varying arguments and calls without a shared instance"""
    status = lint("""\
        class Client:
            def run(self, other, limit):
                self.send(self.limit)
                self.send(limit)
                self.format(self.limit)
                other.visit(self.limit)
                self.external(limit=self.limit)
                self.visit(limit=self.limit + 1)
                self.configure(self.limit)
                self.configure()
                self.register(self.run)

            def send(self, limit): pass
            def visit(self, limit): pass
            def configure(self, limit=None): pass
            def register(self, callback): pass

            @staticmethod
            def format(limit): pass

        class Other:
            def external(self, limit): pass
    """)
    assert status == 0
    assert "CMP010: 0" in capsys.readouterr().out


@pytest.mark.parametrize(
    "decorator", ["property", "functools.cached_property"]
)
def test_property_backed_state(lint, capsys, decorator):
    """Treat property values as state rather than callbacks"""
    status = lint(f"""\
        class Client:
            @{decorator}
            def limit(self): return 5

            def run(self): self.send(self.limit)
            def send(self, limit): pass
    """)
    assert status == 1
    assert "CMP010 Client.send" in capsys.readouterr().out


def test_property_accessors_are_callers(lint, capsys):
    """Inspect both property bodies without treating either as callable"""
    status = lint("""\
        class Client:
            @property
            def limit(self): return self.read(self.config)

            @limit.setter
            def limit(self, value): self.write(self.config, value)

            def run(self): self.send(self.limit)
            def read(self, config): pass
            def write(self, config, value): pass
            def send(self, limit): pass
    """)
    assert status == 1
    output = capsys.readouterr().out
    for method in ("read", "write", "send"):
        assert f"CMP010 Client.{method}" in output


def test_method_callbacks(lint):
    """Exclude static and class methods passed as callbacks"""
    status = lint("""\
        class Client:
            def run(self): self.register(self.on_result, self.on_error)
            def register(self, success, failure): pass

            @staticmethod
            def on_result(result): pass

            @classmethod
            def on_error(cls, error): pass
    """)
    assert status == 0


@pytest.mark.parametrize(
    ("closure", "expected"),
    [
        ("def later(limit): self.send(limit)", 0),
        ("async def later(limit): self.send(limit)", 0),
        ("later = lambda limit: self.send(limit)", 0),
        ("def later(self, limit): self.send(limit)", 1),
        ("def later(other, limit): self = other; self.send(limit)", 1),
        ("later = lambda self, limit: self.send(limit)", 1),
        ("def later(self, value=self.send(1)): pass", 0),
        ("later = lambda self, *, value=self.send(1): None", 0),
        ("def later(): return [self for self in self.send(1)]", 0),
    ],
)
def test_closure_calls(lint, closure, expected):
    """Count varying closure inputs only when self is captured"""
    status = lint(f"""\
        class Client:
            def run(self):
                self.send(self.limit)
                {closure}

            def send(self, limit): pass
    """)
    assert status == expected


def test_closure_decorator_uses_enclosing_self(lint):
    """Inspect decorators even when the function shadows self"""
    status = lint("""\
        class Client:
            def run(self):
                self.send(self.limit)
                @self.send(1)
                async def later(self): pass

            def send(self, limit): pass
    """)
    assert status == 0


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("[self.send(value) for self in clients]", 1),
        ("{self.send(value) for key, self in pairs}", 1),
        ("{key: self.send(key) for key in keys for self in clients}", 1),
        ("(value for self in clients if self.send(value))", 1),
        ("[self.send(value) for value in values]", 0),
        ("[self for self in self.send(value)]", 0),
    ],
)
def test_comprehension_calls(lint, expression, expected):
    """Only the first iterable precedes a comprehension-local self"""
    status = lint(f"""\
        class Client:
            def run(self):
                self.send(self.limit)
                return {expression}

            def send(self, limit): pass
    """)
    assert status == expected


def test_comprehension_does_not_rebind_closure_self(lint):
    """A comprehension target leaves the captured instance available"""
    status = lint("""\
        class Client:
            def run(self):
                self.send(self.limit)
                def later(clients):
                    limits = [self.limit for self in clients]
                    self.send(max(limits))

            def send(self, limit): pass
    """)
    assert status == 0


@pytest.mark.parametrize(
    ("argument", "expected"), [("limit=self.limit", 0), ("self.limit", 1)]
)
def test_positional_only_parameter(lint, argument, expected):
    """Do not bind a keyword captured by kwargs to a positional slot"""
    status = lint(f"""\
        class Client:
            def run(self): self.send({argument})
            def send(self, limit=None, /, **kwargs): pass
    """)
    assert status == expected


if __name__ == "__main__":
    pytest.main(["-q", "--show-capture=all", Path(__file__), "-rapP"])
