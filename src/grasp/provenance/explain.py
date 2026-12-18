from typing import TYPE_CHECKING, Any, Sequence

from grasp.manager import KgManager
from grasp.model import Message
from grasp.provenance.witness import (
    Witness,
    WitnessPlan,
    hidden_subquery_patterns,
    instantiate,
    plan_witness,
    select_witnesses,
    witness_query,
)
from grasp.provenance.why_not import why_not
from grasp.sparql.types import Binding, Row, SelectResult
from grasp.sparql.utils import parse_into_binding
from grasp.utils import FunctionCallException, format_list

if TYPE_CHECKING:
    from grasp.provenance.state import Provenance

# witnesses shown per explanation, the first and last of up to WITNESS_POOL
MAX_WITNESSES = 3
WITNESS_POOL = 100


def parse_binding(
    manager: KgManager,
    plan: WitnessPlan,
    binding: list[tuple[str, str]],
) -> Row:
    prefixes = {**manager.prefixes, **plan.prefixes}
    row: Row = {}
    for var, value in binding:
        name = var.strip().lstrip("?$")
        if name not in plan.variables:
            raise FunctionCallException(
                f"?{name} is not a variable of the WHERE clause, only those "
                "can be bound (not aggregates or other SELECT expressions)",
            )
        parsed = parse_into_binding(
            value.strip(),
            manager.iri_literal_parser,
            prefixes,
        )
        if parsed is None:
            raise FunctionCallException(
                f"Value {value} of ?{name} is neither an IRI nor a literal",
            )
        row[name] = parsed
    return row


def format_value(manager: KgManager, value: Binding | str) -> str:
    if isinstance(value, str):
        # property path as written in the query
        return value
    return manager.format_table_value(manager.table_value(value))


def format_trace_item(item: dict[str, Any]) -> str:
    name = item["written"]
    if item.get("label"):
        name = f"{item['label']} ({name})"

    shown = item.get("shown_by")
    used = item.get("first_used_by")
    parts = []
    if shown is not None:
        parts.append(f"shown in step {shown['step']} by {shown['tool']}")
    elif item["status"] == "retrieved":
        parts.append("known from the start, not shown by a function call")
    elif item["status"] == "noted":
        parts.append("never shown by a function call, but in the notes")
    else:
        parts.append("never shown by a function call")

    if used is not None:
        used_text = f"first used in step {used['step']} by {used['tool']}"
        if shown is not None and used["step"] < shown["step"]:
            # used before any call showed it
            parts.insert(0, f"{used_text} before it was shown")
            parts[1] = f"then {parts[1]}"
        else:
            parts.append(used_text)
    return f"{name}: {', '.join(parts)}"


def format_trace(
    manager: KgManager,
    sparql: str,
    provenance: "Provenance",
    messages: Sequence[Message | dict],
) -> str:
    trace = provenance.query(manager, sparql, messages)
    if "error" in trace:
        return f"Trace of the query items:\n{trace['error']}"
    elif not trace["items"]:
        return "Trace of the query items:\nThe query uses no knowledge graph items"
    items = [format_trace_item(item) for item in trace["items"]]
    return f"Trace of the query items:\n{format_list(items)}"


def format_witness(manager: KgManager, witness: Witness) -> list[str]:
    lines = [
        " ".join(
            format_value(manager, value)
            for value in (triple.subject, triple.predicate, triple.object)
        )
        for triple in witness.triples
    ]
    for condition in witness.conditions:
        values = ", ".join(
            f"?{var} = {format_value(manager, value)}"
            for var, value in condition.bindings.items()
        )
        lines.append(f"{condition.text} with {values}" if values else condition.text)
    return lines


def witness_rows(
    manager: KgManager,
    plan: WitnessPlan,
    binding: Row,
    request_timeout: float | tuple[float, float] | None,
    read_timeout: float | None,
) -> list[Row]:
    query = witness_query(plan, binding, WITNESS_POOL)
    result = manager.execute_sparql(query, request_timeout, read_timeout)
    assert isinstance(result, SelectResult)
    rows = list(result.rows())
    if rows or not any(value.typ == "literal" for value in binding.values()):
        return rows

    # literals that differ only in their form, e.g. 5 and 5.0, do not join
    # via VALUES, so compare them by value
    query = witness_query(plan, binding, WITNESS_POOL, compare_literals=True)
    result = manager.execute_sparql(query, request_timeout, read_timeout)
    assert isinstance(result, SelectResult)
    return list(result.rows())


def format_why_not(
    manager: KgManager,
    plan: WitnessPlan,
    binding: Row,
    request_timeout: float | tuple[float, float] | None,
    read_timeout: float | None,
) -> str:
    if binding:
        header = f"Why not {format_binding(manager, binding)}"
    else:
        header = "Why the query has no result"
    try:
        lines = why_not(
            manager,
            plan,
            binding,
            lambda value: format_value(manager, value),
            request_timeout,
            read_timeout,
        )
    except Exception as e:
        return (
            f"{header}:\nNo solution of the WHERE clause has these values, "
            f"failed to find out why: {e}"
        )
    if binding:
        header += ", no solution of the WHERE clause has these values"
    return f"{header}:\n{format_list(lines)}"


def format_binding(manager: KgManager, binding: Row) -> str:
    return ", ".join(
        f"?{var} = {format_value(manager, value)}" for var, value in binding.items()
    )


def format_why(
    manager: KgManager,
    plan: WitnessPlan,
    binding: Row,
    rows: list[Row],
    numbers: list[int],
) -> str:
    if binding:
        header = f"Why {format_binding(manager, binding)}"
    else:
        header = "Why the query has a result"

    total = f"at least {len(rows)}" if len(rows) >= WITNESS_POOL else str(len(rows))
    solutions = "solution" if len(rows) == 1 else "solutions"
    witnesses = instantiate(
        plan,
        [rows[i - 1] for i in numbers],
        manager.iri_literal_parser,
        {**manager.prefixes, **plan.prefixes},
    )
    parts = [f"{header}, from {total} {solutions} of the WHERE clause:"]
    for number, witness in zip(numbers, witnesses):
        lines = format_witness(manager, witness)
        parts.append(f"Witness {number}:\n{format_list(lines)}")
    return "\n\n".join(parts)


def explain(
    manager: KgManager,
    sparql: str,
    binding: list[tuple[str, str]],
    provenance: "Provenance | None",
    messages: Sequence[Message | dict] | None,
    request_timeout: float | tuple[float, float] | None,
    read_timeout: float | None,
) -> tuple[str, list[str]]:
    # the explanation, and the IRIs its witnesses show
    try:
        plan = plan_witness(sparql, manager.sparql_parser)
    except Exception as e:
        raise FunctionCallException(f"Failed to explain the query: {e}") from e

    row = parse_binding(manager, plan, binding)

    parts = []
    if provenance is not None and messages is not None:
        parts.append(format_trace(manager, sparql, provenance, messages))

    rows = witness_rows(manager, plan, row, request_timeout, read_timeout)
    numbers = select_witnesses(len(rows), MAX_WITNESSES)
    if rows:
        parts.append(format_why(manager, plan, row, rows, numbers))
    else:
        parts.append(
            format_why_not(manager, plan, row, request_timeout, read_timeout),
        )
    iris = [
        value.value
        for i in numbers
        for value in rows[i - 1].values()
        if value.typ == "uri"
    ]

    notes = list(plan.notes)
    hidden = hidden_subquery_patterns(plan, rows) if rows else []
    if hidden:
        notes.append(
            "Triple patterns inside a subquery are not shown, because the "
            f"subquery does not return their variables: {'; '.join(hidden)}"
        )
    if notes:
        parts.append(f"Notes:\n{format_list(notes)}")
    return "\n\n".join(parts), iris
