"""Terminal and pull request reports for function and diff findings"""

import importlib.util
import linecache
from pathlib import Path


RICH_AVAILABLE = importlib.util.find_spec("rich") is not None
if RICH_AVAILABLE:
    from rich.console import Console
    from rich.syntax import Syntax
    from rich.table import Table
    from rich.text import Text


_TITLES = {
    "CMP001": "Accessor-style name",
    "CMP002": "Deep nesting",
    "CMP003": "Mixed abstraction",
    "CMP004": "Complex inline decision",
    "CMP005": "Mixed abstraction",
    "CMP006": "Multiple responsibilities",
    "CMP007": "Misleading name",
    "CMP008": "Excessive fragmentation",
    "CMP009": "Unnecessary complexity (YAGNI)",
    "CMP010": "Redundant instance parameter",
}
_EXCERPT_LINES = 4


def print_report(findings, counts, *, static_only):
    """Show source, reasoning and suggested fixes in location order"""
    console = Console(highlight=False, markup=False, emoji=False)
    for finding in findings:
        _print_finding(console, finding)
        console.print()

    if not findings:
        message = (
            "No static findings." if static_only else "All checks passed!"
        )
        console.print(message, style="bold green")
        return

    total = len(findings)
    files = len({finding.path for finding in findings})
    summary = Text("Static checks: " if static_only else "")
    summary.append(f"{total} finding{'s' if total != 1 else ''}", "bold red")
    summary.append(f" in {files} file{'s' if files != 1 else ''}")
    console.print(summary)
    console.print(
        "  ·  ".join(f"{rule}: {counts[rule]}" for rule in sorted(counts)),
        style="dim",
    )


def print_pr_report(findings, *, static_only):
    """Print a Markdown review with actionable suggestions"""
    print("## COMPASS design review\n")
    if static_only:
        print("> **Static checks only.** No LLM results are included.\n")
    if not findings:
        print("No findings from the completed checks.")
        return

    print(
        "Please address each finding below. Verify it against the code, "
        "make the smallest fix that preserves the intended behavior, and "
        "run the relevant tests. If a finding doesn't apply, explain why "
        "in your reply."
    )
    if any(finding.why for finding in findings):
        print(
            "\nFindings marked **LLM** come from a local review, not CI. "
            "Use the reasoning below; no model access is required."
        )
    for finding in findings:
        _print_pr_finding(finding)


def _print_pr_finding(finding):
    """Keep each finding and its proposed fix in one checklist item"""
    title = f"**{finding.rule} — {_TITLES[finding.rule]}**"
    if finding.why:
        title += " (LLM)"
    location = f"`{finding.location}`"
    if finding.end_line > finding.line:
        location += f" (lines {finding.line}-{finding.end_line})"
    message = finding.message
    if not finding.why:
        message = f"`{finding.name}` {message}"
    elif finding.end_line:
        location += f" in `{finding.name}`"
    print(f"\n- [ ] {title} · {location}")
    print(f"  - **Issue:** {' '.join(message.split())}")
    if finding.why:
        print(f"  - **Why:** {' '.join(finding.why.split())}")
    print(f"  - **Suggested fix:** {' '.join(finding.suggestion.split())}")


def _print_finding(console, finding):
    """Keep the rule and location visible above the code and advice"""
    heading = Text.assemble(
        (finding.rule, "bold red"), (f"  {_TITLES[finding.rule]}", "bold")
    )
    if finding.why:
        heading.append("  ·  LLM", "magenta")
    console.print(heading)
    location = Text.assemble(("  --> ", "bold cyan"), finding.location)
    if finding.why and finding.end_line:
        location.append(f"  in {finding.name}")
        if finding.end_line > finding.line:
            location.append(
                f" (lines {finding.line}-{finding.end_line})", "dim"
            )
    console.print(location)
    _print_excerpt(console, finding)

    details = Table.grid(padding=(0, 1))
    details.add_column(justify="right", no_wrap=True)
    details.add_column()
    message = Text()
    if not finding.why:
        message.append(f"{finding.name} ", "bold")
    message.append(finding.message)
    details.add_row(Text("  issue:", "bold"), message)
    if finding.why:
        details.add_row(Text("why:", "bold cyan"), Text(finding.why))
    details.add_row(Text("help:", "bold green"), Text(finding.suggestion))
    console.print(details)


def _print_excerpt(console, finding):
    """Show the affected code with original line numbers"""
    lines = linecache.getlines(str(Path(finding.path).resolve()))
    start = finding.line - 1
    end = min(finding.end_line or finding.line, start + _EXCERPT_LINES)
    code = "".join(lines[start:end]).rstrip()
    if code:
        console.print(
            Syntax(
                code,
                "python",
                theme="ansi_dark",
                line_numbers=True,
                start_line=finding.line,
                highlight_lines={finding.line},
                dedent=True,
                word_wrap=True,
            )
        )
