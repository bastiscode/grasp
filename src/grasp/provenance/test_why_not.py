from grasp.provenance.test_witness import PREFIXES, SPARQL_PARSER, plan, uri
from grasp.provenance.why_not import Checker, check_query, why_not
from grasp.sparql.utils import parse_string


def run(body: str, binding: dict, matches, values: dict | None = None):
    # the stub endpoint has a solution for every check of patterns and filter
    # texts that matches accepts, values gives the solutions of value lookups
    # by variable; checks with VALUES see their texts before the patterns
    def rows(
        self,
        patterns,
        variables,
        filters=None,
        projection="*",
        limit=1,
        with_values=False,
    ):
        texts = [v.text for v in self.plan.values] if with_values else []
        if not matches(texts + patterns, [f.text for f in filters or []]):
            return []
        var = projection.removeprefix("DISTINCT ?")
        if projection == "*":
            return [{}]
        return [{var: value} for value in (values or {}).get(var, [])]

    original = Checker.rows
    Checker.rows = rows  # type: ignore
    try:
        return why_not(None, plan(body), binding, lambda v: v.value, None, None)  # type: ignore
    finally:
        Checker.rows = original


BODY = "SELECT ?x WHERE { ?x :a ?y . ?y :b :C FILTER(?y != :D) }"
A, B = "?x :a ?y", "?y :b :C"


def test_check_query():
    p = plan(BODY)
    q = check_query(p, [A, B], {"x": uri("X")}, p.filters, "*", 1)
    parse_string(q, SPARQL_PARSER)
    assert q == (
        PREFIXES + "SELECT * WHERE { ?x :a ?y . ?y :b :C FILTER ( ?y != :D ) "
        "VALUES (?x) { (<http://ex.org/X>) } } LIMIT 1"
    )


def test_single_pattern_without_match():
    [line] = run(BODY, {"x": uri("X")}, lambda patterns, _: A not in patterns)
    assert line == "No triple matches ?x :a ?y"


def test_alternatives_of_pattern_with_known_terms():
    body = "SELECT ?x WHERE { ?x :a :C }"
    alt = "?x :a ?_alt"
    [line] = run(
        body,
        {"x": uri("X")},
        lambda patterns, _: patterns == [alt],
        {"_alt": [uri("E")]},
    )
    assert line == (
        "No triple matches ?x :a :C, instead:\n  - Values of ?x :a: http://ex.org/E"
    )


def test_join_without_match():
    [line] = run(
        BODY,
        {"x": uri("X")},
        lambda patterns, _: len(patterns) == 1,
        {"y": [uri("Y")]},
    )
    assert line.startswith("Each triple pattern matches on its own, but ?y :b :C")
    assert line.endswith("  - ?y is e.g. http://ex.org/Y")


def test_filter_without_match():
    p = plan(BODY)
    # the joined patterns match, the filter removes them
    [line] = run(
        BODY,
        {"x": uri("X")},
        lambda _, filters: not filters,
        {"y": [uri("D")]},
    )
    assert line.startswith(f"The triple patterns match, but {p.filters[0].text}")
    assert line.endswith("  - ?y is e.g. http://ex.org/D")


def test_other_parts_exclude():
    body = "SELECT ?x WHERE { ?x :a :C MINUS { ?x :b :D } }"
    [line] = run(body, {"x": uri("X")}, lambda *_: True)
    assert "other parts of the query exclude them" in line


def test_filters_fail_only_together():
    body = "SELECT ?x WHERE { ?x :a ?y FILTER(?y > 1) FILTER(?y < 0) }"
    lines = run(
        body,
        {},
        lambda patterns, filters: len(filters) < 2,
        {"y": [uri("Y")]},
    )
    assert lines == [
        "Each FILTER passes some solutions of the triple patterns, but "
        "FILTER ( ?y < 0 ) removes all that pass the FILTERs before it, in which:\n"
        "  - ?y is e.g. http://ex.org/Y"
    ]


def test_values_block_excludes_all():
    body = "SELECT ?x WHERE { VALUES ?x { :X } ?x :a ?y }"
    assert [v.text for v in plan(body).values] == ["VALUES ?x { :X }"]
    lines = run(
        body,
        {},
        lambda patterns, filters: not patterns[0].startswith("VALUES"),
        {"x": [uri("X")]},
    )
    assert lines == [
        "Each triple pattern matches on its own, but ?x :a ?y matches none of "
        "the solutions of the VALUES and patterns before it"
    ]
