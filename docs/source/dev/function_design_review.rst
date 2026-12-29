Function design review
======================

Run the design check from the repository root, or pass specific Python
files and directories to narrow the review:

.. code-block:: shell

    pixi run -e pdev lint-design
    python support/lint/lint_design.py compass/web compass/services/openai.py

The default scan reads ``compass/`` without importing it and skips the
generated ``compass/_version.py``. It requires only Python 3.12 or later.
The Python lint job runs the same scan.
It reports locations in the log and rule totals in the job summary.
For example::

    compass/example.py:8:5: CMP001 Client._get_value starts with get/set. Name the specific action.

* **CMP001** flags ``get`` or ``set`` as the first word after leading
  underscores, except for special methods such as ``__get__``.
* **CMP002** points to the first control-flow block beyond three levels
  in each function. Stacked context managers may be perfectly cohesive.
* **CMP003** identifies a block of related statements that could become a
  helper within a larger workflow. The diagnostic lists the block's lines,
  local inputs, temporary variables and suggested result.
* **CMP004** identifies an ``if`` or ``elif`` that performs several
  transformations while making a decision. Consider naming the decision
  with a predicate and keeping the workflow calls in the caller.
* **CMP010** flags a method parameter when every visible ``self`` call
  in the class passes the same instance attribute, positionally or by
  keyword. It also recognizes a same-named flag in a boolean expression
  such as ``check_seed=self.check_seed and depth == 0``. Read the
  attribute in the receiving method and preserve the guard there. Check
  for external callers before removing a public parameter.

For example, a function that searches for a website, checks candidates
and returns a verified URL may also spell out how to build each query:

.. code-block:: python

    name = jurisdiction.full_name_the_prefixed
    short = name.removeprefix("the ")
    first = f"{short} website".casefold().replace(",", "")
    second = f"main website {name}".casefold().replace(",", "")
    links = search(queries=[first, second])
    return verify(links)

CMP003 suggests moving the first four statements into a helper that takes
``jurisdiction`` and returns ``[first, second]``. The search then reads
``links = search(queries=_website_search_queries(jurisdiction))``.
For CMP004, a check such as ``"non-participating" in
text.casefold().replace("\n", "").replace(" ", "-")`` could instead read
``_mentions_non_participation(text)``.

Both rules work on synchronous and asynchronous functions. CMP003 looks
for at least three related statements, at most three local inputs, a
temporary confined to the block and at most one logical result. It looks
for two separate calls outside the block. CMP004 requires a comparison or
boolean expression with at least three transformations and a separate
call in the function. Simple chains such as ``path.lower().endswith(".pdf")``
do not qualify. Each rule reports at most one candidate per function.

These checks use syntax and local reads and writes, not type information
or a complete control-flow analysis. They cannot prove that an extraction
is safe. Check mutations, captured variables, exceptions and early returns
before moving code. A short, cohesive operation may be clearer inline.

The linter exits with status 0 for a clean scan or 1 for any finding,
including a naming suggestion. A bad path, unreadable or invalid source,
or empty scan results in status 2. Use the
`function design self-review <https://github.com/NatLabRockies/COMPASS/blob/main/.github/copilot-instructions.md#function-design-self-review>`_
to decide whether a named helper would clarify the caller. Keep cohesive
code together and preserve required interface names.


Optional LLM design checks
--------------------------

Pass ``--llm-config`` to augment the static report. The default command
and CI never call a model. Review requires the ``pdev`` environment and
a model that supports structured JSON output. Use a trusted COMPASS run
configuration (including inherited JSON5 settings) or a file containing
just its ``model`` setting. A model assigned to the ``code_review`` task
takes precedence over ``default``. For example:

.. code-block:: json

    {
        "model": [{
            "name": "my-review-deployment",
            "client_type": "azure",
            "tasks": ["code_review"]
        }]
    }

Use environment variables for credentials. Review sends source code to
the configured provider and may incur charges. Only review code you are
authorized to share, and check it for secrets first. Preview the scope
before making requests:

.. code-block:: shell

    pixi run -e pdev lint-design --llm-config run.json5 --dry-run
    pixi run -e pdev lint-design --llm-config run.json5 --diff main --max-functions 10
    pixi run -e pdev lint-design --llm-config run.json5 compass/scripts/download.py --dry-run

With no paths, the model reviews tracked functions changed under
``compass/`` relative to ``HEAD``, including staged and unstaged edits.
``--diff REF`` compares the worktree to the merge base of ``HEAD`` and
``REF``. Pass files or directories without ``--diff`` or ``--intent`` to
review every function in them, including untracked files. These filters do
not hide static findings in the scanned paths. Above 25 functions the command
stops before sending anything; set ``--max-functions`` to change the limit.
``--all`` explicitly selects the full scope (by default ``compass/``)
and removes the limit unless you supply one.

``--dry-run`` lists targets and estimates input tokens at four characters
per token. It checks that the config file exists but does not load it or
contact a model. Live reviews run concurrently through the same COMPASS
service as pipeline runs. The service starts requests while tracked usage
is below the model's ``llm_service_rate_limit`` and resumes as usage falls
out of the rolling window. This is not a hard token cap: a request can
cross the threshold, and completion tokens are counted as responses arrive.
``--max-functions`` limits the function count, not concurrency or diff size.

Progress reports follow completion order; the final findings stay sorted
by source location. The model's ``llm_call_kwargs.timeout`` bounds each
request in seconds (300 by default), including retries but not time spent
waiting in the queue. Each selected function gets one request covering all
four rules, whether or not it triggered a static finding. The prompt includes
the qualified name, numbered source (including comments and decorators)
and up to 4,000 characters of directly called same-file helper definitions,
which may be unchanged.

* **CMP005** identifies implementation details that interrupt a workflow
  and asks for a specific extraction, complementing CMP003.
* **CMP006** identifies independent responsibilities, even if both are
  expressed at the same level of abstraction.
* **CMP007** flags a materially misleading name, such as a validation
  function that unexpectedly persists data, not a naming preference.
* **CMP008** identifies helpers that add indirection without clarifying
  the caller. Short helpers alone do not justify inlining.

Diff-level review (CMP009)
--------------------------

Pass ``--intent`` to check whether the change adds unnecessary complexity
for the stated goal (YAGNI). For example, if an idle worker spins, CMP009
can flag a change to cancellation policy for all workers when a local wait
would suffice. It asks for a concrete cost and a smaller alternative, not
a shorter diff. Missing tests alone are not evidence of overengineering.

.. code-block:: shell

    pixi run -e pdev lint-design --llm-config run.json5 --dry-run \
        --intent "Stop the rate-limited worker from spinning when idle" \
        compass/services tests/python/unit/services

Remove ``--dry-run`` to run the review. ``--intent`` implies ``--diff HEAD``
even with explicit paths. Use ``--diff main`` to include branch changes.
It cannot be combined with ``--all``. The default scope is ``compass/``;
include relevant tests or other Python paths explicitly.

In addition to reviewing changed functions, the model receives **one extra
request** with the intent and the selected tracked Python patches, including
removed lines from modified files. Check both for secrets. Untracked and
deleted files are excluded. The preview lists the files and includes this
request in its token estimate. Module-level additions count even if no
function changed. If there are no added lines, no diff request is made.

CMP009 findings point to added lines. Function findings give a line range.
Both include evidence, impact and a proposed fix.
Local context is incomplete and responses can vary. Model findings also
fail lint. A failed request or invalid response exits with status 2 rather
than reporting a clean review. The model never edits the code.
