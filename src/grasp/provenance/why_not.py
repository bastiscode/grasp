from typing import Callable

from grasp.manager import KgManager
from grasp.provenance.witness import (
    FilterPattern,
    TriplePattern,
    WitnessPlan,
    binding_values,
    is_var,
    var_name,
)
from grasp.sparql.types import Binding, Row, SelectResult
from grasp.utils import format_list

# values shown for a variable or an alternative of a pattern
MAX_VALUES = 5

# fresh variable for the alternatives of a pattern
ALT = "?_alt"

Format = Callable[[Binding], str]


def pattern_text(pattern: TriplePattern) -> str:
    return f"{pattern.subject} {pattern.predicate} {pattern.object}"


def pattern_variables(pattern: TriplePattern) -> set[str]:
    terms = [pattern.subject, pattern.object]
    if not pattern.is_path:
        terms.append(pattern.predicate)
    return {var_name(term) for term in terms if is_var(term)}


def check_query(
    plan: WitnessPlan,
    patterns: list[str],
    binding: Row,
    filters: list[FilterPattern],
    projection: str,
    limit: int,
    values: list[str] | None = None,
) -> str:
    # the patterns and filters with the values of their variables, after the
    # given VALUES blocks; literals are compared by value, e.g. 5 matches 5.0
    body = " . ".join(patterns)
    parts = [
        *(values or []),
        body,
        *(flt.text for flt in filters),
        binding_values(binding, True),
    ]
    where = " ".join(part for part in parts if part)
    query = [plan.prologue, f"SELECT {projection}"]
    if plan.dataset:
        query.append(plan.dataset)
    query.append(f"WHERE {{ {where} }} LIMIT {limit}")
    return " ".join(part for part in query if part)


class Checker:
    def __init__(
        self,
        manager: KgManager,
        plan: WitnessPlan,
        binding: Row,
        request_timeout: float | tuple[float, float] | None,
        read_timeout: float | None,
    ) -> None:
        self.manager = manager
        self.plan = plan
        self.binding = binding
        self.request_timeout = request_timeout
        self.read_timeout = read_timeout

    def rows(
        self,
        patterns: list[str],
        variables: set[str],
        filters: list[FilterPattern] | None = None,
        projection: str = "*",
        limit: int = 1,
        with_values: bool = False,
    ) -> list[Row]:
        values = self.plan.values if with_values else []
        variables = variables.union(*(v.variables for v in values))
        binding = {var: v for var, v in self.binding.items() if var in variables}
        query = check_query(
            self.plan,
            patterns,
            binding,
            filters or [],
            projection,
            limit,
            [v.text for v in values],
        )
        result = self.manager.execute_sparql(
            query,
            self.request_timeout,
            self.read_timeout,
        )
        assert isinstance(result, SelectResult)
        return list(result.rows())

    def matches(
        self,
        patterns: list[TriplePattern],
        filters: list[FilterPattern] | None = None,
        with_values: bool = False,
    ) -> bool:
        variables = set().union(*(pattern_variables(p) for p in patterns))
        texts = [pattern_text(p) for p in patterns]
        return bool(
            self.rows(texts, variables, filters, with_values=with_values),
        )

    def values(
        self,
        patterns: list[TriplePattern],
        var: str,
        filters: list[FilterPattern] | None = None,
    ) -> list[Binding]:
        # some values of a variable in the solutions of the patterns, the
        # VALUES blocks and the filters
        variables = set().union(*(pattern_variables(p) for p in patterns))
        texts = [pattern_text(p) for p in patterns]
        rows = self.rows(
            texts,
            variables,
            filters,
            f"DISTINCT ?{var}",
            MAX_VALUES,
            with_values=True,
        )
        return [row[var] for row in rows if var in row]

    def examples(
        self,
        patterns: list[TriplePattern],
        variables: list[str],
        filters: list[FilterPattern] | None,
        fmt: Format,
    ) -> list[str]:
        lines = []
        for var in variables:
            values = self.values(patterns, var, filters)
            if values:
                shown = ", ".join(fmt(value) for value in values)
                lines.append(f"?{var} is e.g. {shown}")
        return lines

    def known(self, term: str) -> bool:
        # a constant of the query or a bound variable
        return not is_var(term) or var_name(term) in self.binding

    def alternatives(self, pattern: TriplePattern, fmt: Format) -> list[str]:
        # what exists instead of a pattern without match: the objects of its
        # subject and property, and the properties between subject and object
        s, p, o = pattern.subject, pattern.predicate, pattern.object
        variables = pattern_variables(pattern)
        lines = []
        relaxed = []
        if self.known(s) and self.known(o):
            relaxed.append((f"{s} {p} {ALT}", f"Values of {s} {p}"))
            if not pattern.is_path:
                relaxed.append((f"{s} {ALT} {o}", f"Properties from {s} to {o}"))
                relaxed.append((f"{o} {ALT} {s}", f"Properties from {o} to {s}"))

        for text, description in relaxed:
            rows = self.rows(
                [text],
                variables,
                projection=f"DISTINCT {ALT}",
                limit=MAX_VALUES + 1,
            )
            values = [row[var_name(ALT)] for row in rows if var_name(ALT) in row]
            if not values:
                continue
            shown = ", ".join(fmt(value) for value in values[:MAX_VALUES])
            more = ", ..." if len(values) > MAX_VALUES else ""
            lines.append(f"{description}: {shown}{more}")
        return lines


def why_not(
    manager: KgManager,
    plan: WitnessPlan,
    binding: Row,
    fmt: Format,
    request_timeout: float | tuple[float, float] | None,
    read_timeout: float | None,
) -> list[str]:
    # the first parts of the query that no solution with the values passes:
    # single triple patterns, then the patterns joined in query order, then
    # the FILTERs; only patterns and FILTERs outside OPTIONAL, UNION and
    # subqueries are checked
    checker = Checker(manager, plan, binding, request_timeout, read_timeout)
    required = [p for p in plan.triples if not p.markers and not p.in_subquery]

    failing = [p for p in required if not checker.matches([p])]
    if failing:
        lines = []
        for pattern in failing:
            alternatives = checker.alternatives(pattern, fmt)
            line = f"No triple matches {pattern_text(pattern)}"
            if alternatives:
                line += f", instead:\n{format_list(alternatives, indent=2)}"
            lines.append(line)
        return lines

    # the VALUES blocks come first, so the first pattern can fail with them
    values = checker.plan.values
    before_vars = set().union(*(v.variables for v in values))
    for k in range(0 if values else 1, len(required)):
        if checker.matches(required[: k + 1], with_values=True):
            continue
        pattern = required[k]
        before = before_vars.union(*(pattern_variables(p) for p in required[:k]))
        shared = sorted((pattern_variables(pattern) & before) - set(binding))
        parts = "VALUES and patterns" if values else "patterns"
        line = (
            f"Each triple pattern matches on its own, but {pattern_text(pattern)} "
            f"matches none of the solutions of the {parts} before it"
        )
        examples = checker.examples(required[:k], shared, None, fmt)
        if examples:
            line += f", in which:\n{format_list(examples, indent=2)}"
        return [line]

    filters = [flt for flt in plan.filters if not flt.markers]
    lines = []
    for flt in filters:
        if checker.matches(required, [flt], with_values=True):
            continue
        line = f"The triple patterns match, but {flt.text} removes all their solutions"
        variables = [var for var in flt.variables if var not in binding]
        examples = checker.examples(required, variables, None, fmt)
        if examples:
            line += f", in which:\n{format_list(examples, indent=2)}"
        lines.append(line)
    if lines:
        return lines

    # each FILTER passes some solutions, but not all of them together
    for k in range(1, len(filters)):
        if checker.matches(required, filters[: k + 1], with_values=True):
            continue
        flt = filters[k]
        line = (
            f"Each FILTER passes some solutions of the triple patterns, but "
            f"{flt.text} removes all that pass the FILTERs before it"
        )
        variables = [var for var in flt.variables if var not in binding]
        examples = checker.examples(required, variables, filters[:k], fmt)
        if examples:
            line += f", in which:\n{format_list(examples, indent=2)}"
        return [line]

    together = "match these values together" if binding else "have solutions"
    return [
        "The triple patterns and FILTERs outside OPTIONAL, UNION and subqueries "
        f"{together}, so other parts of the query exclude them, "
        "e.g. OPTIONAL parts that do not bind them, UNION branches, subqueries, "
        "MINUS, FILTER NOT EXISTS, BIND or VALUES"
    ]
