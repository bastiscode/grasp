from dataclasses import dataclass, field

from grammar_utils.parse import LR1Parser  # type: ignore

from grasp.sparql.types import Binding, Row
from grasp.sparql.utils import (
    SparqlException,
    find,
    find_all,
    find_terminals,
    parse_into_binding,
    parse_prefixes,
    parse_string,
    parse_to_string,
)

# marker variables are recognizable by this prefix and hidden from witnesses
MARKER_PREFIX = "_prov_m"

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"

# patterns below these nodes never contribute witness triples
EXCLUDED = {
    "MinusGraphPattern",
    "ServiceGraphPattern",
    "ExistsFunc",
    "NotExistsFunc",
    "Bind",
    "InlineData",
}

IRI_TERMINALS = {"IRIREF", "PNAME_LN", "PNAME_NS"}


@dataclass
class TriplePattern:
    # terms as written in the query; variables keep their ? or $ sigil
    subject: str
    predicate: str
    object: str
    # predicate is a property path other than a single (inverse) IRI
    is_path: bool
    # markers of all enclosing OPTIONAL / UNION branches
    markers: tuple[str, ...]
    # inside a subquery, whose variables the outer query may not see
    in_subquery: bool = False


@dataclass
class FilterPattern:
    text: str
    variables: list[str]
    markers: tuple[str, ...]


@dataclass
class ValuesPattern:
    # a VALUES block inside the WHERE clause
    text: str
    variables: list[str]


@dataclass
class WitnessPlan:
    query_type: str
    prologue: str
    dataset: str
    # instrumented WHERE clause group graph pattern, including a trailing
    # top-level VALUES clause of the original query if there was one
    where: str
    # variables (without sigil) of the WHERE clause, which can be bound
    variables: list[str]
    triples: list[TriplePattern]
    filters: list[FilterPattern]
    prefixes: dict[str, str]
    # parts of the query that are never instantiated
    notes: list[str] = field(default_factory=list)
    # VALUES blocks outside OPTIONAL, UNION and subqueries
    values: list[ValuesPattern] = field(default_factory=list)


@dataclass
class WitnessTriple:
    subject: Binding
    predicate: Binding | str
    object: Binding
    # for property paths the predicate is the path as written in the query
    is_path: bool = False
    # names of the variables subject, predicate and object are bound from,
    # None for constants written in the query
    variables: tuple[str | None, str | None, str | None] = (None, None, None)

    def key(self) -> tuple:
        return (self.subject, str(self.predicate), self.object)


@dataclass
class Condition:
    text: str
    bindings: dict[str, Binding]


@dataclass
class Witness:
    triples: list[WitnessTriple]
    conditions: list[Condition]
    bindings: dict[str, Binding]


def var_name(var: str) -> str:
    return var[1:]


def is_var(term: str) -> bool:
    return term.startswith("?") or term.startswith("$")


def variables_of(node: dict) -> list[str]:
    seen = []
    for var in find_all(node, {"VAR1", "VAR2"}):
        name = var_name(var["value"])
        if name not in seen:
            seen.append(name)
    return seen


def raw(value: str) -> dict:
    return {"name": "_raw", "value": value}


class Planner:
    def __init__(self) -> None:
        self.triples: list[TriplePattern] = []
        self.filters: list[FilterPattern] = []
        self.notes: list[str] = []
        self.values: list[ValuesPattern] = []
        self.num_markers = 0
        # filters inside subqueries constrain bindings that witnesses of the
        # outer query do not see, so they are not reported as conditions
        self.subquery_depth = 0

    def new_marker(self) -> str:
        marker = f"?{MARKER_PREFIX}{self.num_markers}"
        self.num_markers += 1
        return marker

    def walk(self, node: dict, markers: tuple[str, ...]) -> None:
        name = node["name"]

        if name == "InlineData" and not markers and self.subquery_depth == 0:
            self.values.append(
                ValuesPattern(parse_to_string(node), variables_of(node)),
            )
            return

        elif name in EXCLUDED:
            if name == "ServiceGraphPattern":
                self.notes.append(
                    f"SERVICE pattern not instantiated: {parse_to_string(node)}"
                )
            return

        elif name == "Filter":
            if self.subquery_depth == 0:
                self.filters.append(
                    FilterPattern(parse_to_string(node), variables_of(node), markers)
                )
            return

        elif name == "SubSelect":
            self.subquery_depth += 1
            for child in node.get("children", []):
                self.walk(child, markers)
            self.subquery_depth -= 1
            return

        elif name == "TriplesSameSubjectPath":
            self.extract_triples(node, markers)
            return

        elif name == "OptionalGraphPattern":
            ggp = find(node, "GroupGraphPattern")
            assert ggp is not None, "OPTIONAL without group graph pattern"
            self.walk_branch(ggp, markers)
            return

        elif name == "GroupOrUnionGraphPattern" and find_child(node, "UNION"):
            for ggp in union_branches(node):
                self.walk_branch(ggp, markers)
            return

        for child in node.get("children", []):
            self.walk(child, markers)

    def walk_branch(self, ggp: dict, markers: tuple[str, ...]) -> None:
        marker = self.new_marker()
        self.walk(ggp, markers + (marker,))
        add_marker(ggp, marker)

    def extract_triples(self, node: dict, markers: tuple[str, ...]) -> None:
        children = node["children"]
        if children[0]["name"] != "VarOrTerm":
            self.notes.append(
                f"Blank node pattern not instantiated: {parse_to_string(node)}"
            )
            return

        subject = parse_to_string(children[0])
        for verb, objects in verb_object_pairs(children[1]):
            predicate, is_path, inverse = verb_term(verb)
            for obj in object_nodes(objects):
                term = obj["children"][0]
                if term["name"] != "VarOrTerm":
                    self.notes.append(
                        f"Blank node pattern not instantiated: {parse_to_string(obj)}"
                    )
                    continue

                s, o = subject, parse_to_string(term)
                if inverse:
                    s, o = o, s

                self.triples.append(
                    TriplePattern(
                        s,
                        predicate,
                        o,
                        is_path,
                        markers,
                        self.subquery_depth > 0,
                    )
                )


def find_child(node: dict, name: str) -> dict | None:
    return next((c for c in node.get("children", []) if c["name"] == name), None)


def union_branches(node: dict) -> list[dict]:
    # GroupOrUnionGraphPattern: GroupGraphPattern ('UNION' GroupOrUnionGraphPattern)?
    branches = []
    while node is not None:
        ggp = find_child(node, "GroupGraphPattern")
        assert ggp is not None, "UNION without group graph pattern"
        branches.append(ggp)
        node = find_child(node, "GroupOrUnionGraphPattern")  # type: ignore
    return branches


def add_marker(ggp: dict, marker: str) -> None:
    # bind the marker at the end of the group; it is bound in a solution
    # exactly if the group matched
    bind = raw(f"BIND(true AS {marker})")
    sub = find_child(ggp, "GroupGraphPatternSub")
    if sub is not None:
        sub["children"].append(bind)
        return

    sub_select = find_child(ggp, "SubSelect")
    if sub_select is not None:
        inner = {"name": "GroupGraphPattern", "children": ggp["children"]}
        ggp["children"] = [raw("{"), inner, bind, raw("}")]
        return

    # empty group {}
    ggp["children"] = [raw("{"), bind, raw("}")]


def verb_object_pairs(node: dict) -> list[tuple[dict, dict]]:
    # PropertyListPathNotEmpty: VerbPathOrSimple ObjectListPath
    #   (';' (VerbPathOrSimple ObjectList)?)*
    pairs = []
    verb = None
    for child in node.get("children", []):
        if child["name"] == "VerbPathOrSimple":
            verb = child
        elif child["name"] in {"ObjectListPath", "ObjectList"}:
            assert verb is not None, "object list without verb"
            pairs.append((verb, child))
        elif child["name"] == "VerbPathObjectListOptional":
            pairs.extend(verb_object_pairs(child))
    return pairs


def object_nodes(node: dict) -> list[dict]:
    # ObjectListPath: ObjectPath (',' ObjectListPath)?, same for ObjectList;
    # returns the GraphNodePath / GraphNode nodes
    objects = []
    for child in node.get("children", []):
        if child["name"] in {"ObjectPath", "Object"}:
            objects.append(child["children"][0])
        elif child["name"] in {"ObjectListPath", "ObjectList"}:
            objects.extend(object_nodes(child))
    return objects


def verb_term(verb: dict) -> tuple[str, bool, bool]:
    # returns (predicate, is_path, inverse)
    text = parse_to_string(verb)
    terminals = list(find_terminals(verb))
    if len(terminals) == 1:
        terminal = terminals[0]
        if terminal["name"] in IRI_TERMINALS or terminal["name"] in {"VAR1", "VAR2"}:
            return terminal["value"], False, False
        elif terminal["value"] == "a":
            return f"<{RDF_TYPE}>", False, False

    elif (
        len(terminals) == 2
        and terminals[0]["value"] == "^"
        and terminals[1]["name"] in IRI_TERMINALS
    ):
        return terminals[1]["value"], False, True

    return text, True, False


def plan_witness(sparql: str, parser: LR1Parser) -> WitnessPlan:
    parse, _ = parse_string(sparql, parser, skip_empty=True, collapse_single=False)

    query = find(parse, "Query")
    if query is None:
        raise SparqlException("only queries are supported", sparql)

    query_type = find(query, "QueryType")
    assert query_type is not None
    typed = query_type["children"][0]
    if typed["name"] not in {"SelectQuery", "AskQuery"}:
        raise SparqlException("only SELECT and ASK queries are supported", sparql)

    prologue = find_child(query, "Prologue")
    where_clause = find_child(typed, "WhereClause")
    assert where_clause is not None
    ggp = find_child(where_clause, "GroupGraphPattern")
    assert ggp is not None

    datasets = [
        parse_to_string(dataset)
        for dataset in find_all(typed, "DatasetClause", skip={"WhereClause"})
    ]

    variables = variables_of(ggp)

    planner = Planner()
    planner.walk(ggp, ())

    modifier = find_child(typed, "SolutionModifier")
    if modifier is not None and modifier.get("children"):
        planner.notes.append(
            "GROUP BY, HAVING, ORDER BY, LIMIT and OFFSET of the query are not "
            "applied, the witnesses show why the values match its WHERE clause"
        )

    if not planner.triples and find(ggp, "TriplesSameSubjectPath") is not None:
        planner.notes.append(
            "All triple patterns of the query are inside FILTER (NOT) EXISTS, "
            "MINUS or SERVICE, so no knowledge graph triples witness its result. "
            "NOT EXISTS and MINUS also hold if nothing matches at all, so the "
            "result may be vacuously true"
        )
    elif not planner.triples:
        planner.notes.append(
            "The query has no triple patterns, so its result is not derived "
            "from knowledge graph triples (e.g. constants in VALUES or BIND)"
        )

    where = parse_to_string(ggp)
    values = find_child(query, "ValuesClause")
    if values is not None and values.get("children"):
        where = f"{where} {parse_to_string(values)}"

    return WitnessPlan(
        query_type="select" if typed["name"] == "SelectQuery" else "ask",
        prologue=parse_to_string(prologue) if prologue is not None else "",
        dataset=" ".join(datasets),
        where=where,
        variables=variables,
        triples=planner.triples,
        filters=planner.filters,
        prefixes=parse_prefixes(prologue),
        notes=planner.notes,
        values=planner.values,
    )


def escape_string(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def binding_to_sparql(binding: Binding) -> str | None:
    # None for values that cannot be bound (blank nodes)
    if binding.typ == "uri":
        return f"<{binding.value}>"
    elif binding.typ == "literal":
        lit = f'"{escape_string(binding.value)}"'
        if binding.lang is not None:
            return f"{lit}@{binding.lang}"
        elif binding.datatype is not None:
            return f"{lit}^^<{binding.datatype}>"
        return lit
    return None


def binding_values(binding: Row, compare_literals: bool = False) -> str:
    # VALUES clause for the given variables, the others stay free; literals
    # are compared by value instead if wanted, e.g. 5 equals 5.0
    values = {}
    filters = []
    for var, value in binding.items():
        term = binding_to_sparql(value)
        if term is None:
            continue
        elif value.typ == "literal" and compare_literals:
            filters.append(f"?{var} = {term}")
        else:
            values[f"?{var}"] = term

    parts = []
    if values:
        parts.append(f"VALUES ({' '.join(values)}) {{ ({' '.join(values.values())}) }}")
    if filters:
        parts.append(f"FILTER({' && '.join(filters)})")
    return " ".join(parts)


def witness_query(
    plan: WitnessPlan,
    binding: Row,
    limit: int,
    compare_literals: bool = False,
) -> str:
    # the original WHERE clause is nested as its own group, so the VALUES
    # clause joins with its result instead of interfering with BINDs inside
    # it; the given variables must be bound there, since a variable left
    # unbound, e.g. by an OPTIONAL, joins with any value
    parts = [plan.prologue, "SELECT DISTINCT *"]
    if plan.dataset:
        parts.append(plan.dataset)

    where = plan.where
    if binding:
        bound = " && ".join(f"BOUND(?{var})" for var in binding)
        where = f"{{ {where} FILTER({bound}) }}"
    values = binding_values(binding, compare_literals)
    parts.append(f"WHERE {{ {where} {values} }}")
    parts.append(f"LIMIT {limit}")
    return " ".join(part for part in parts if part)


def is_marker(var: str) -> bool:
    return var.startswith(MARKER_PREFIX)


def resolve(
    term: str,
    row: Row,
    parser: LR1Parser,
    prefixes: dict[str, str],
) -> Binding | None:
    if is_var(term):
        return row.get(var_name(term))

    binding = parse_into_binding(term, parser, prefixes)
    if binding is None:
        # e.g. a numeric or boolean literal the IRI/literal grammar rejects
        return Binding(typ="literal", value=term)
    return binding


def instantiate(
    plan: WitnessPlan,
    rows: list[Row],
    parser: LR1Parser,
    prefixes: dict[str, str],
) -> list[Witness]:
    # parser is the IRI and literal parser; prefixes should include the ones
    # declared in the query (plan.prefixes)
    witnesses = []
    for row in rows:
        active = {f"?{var}" for var in row if is_marker(var)}
        triples: list[WitnessTriple] = []
        seen = set()
        for pattern in plan.triples:
            if not active.issuperset(pattern.markers):
                continue

            subject = resolve(pattern.subject, row, parser, prefixes)
            obj = resolve(pattern.object, row, parser, prefixes)
            if pattern.is_path:
                predicate: Binding | str | None = pattern.predicate
            else:
                predicate = resolve(pattern.predicate, row, parser, prefixes)

            if subject is None or predicate is None or obj is None:
                # unbound variable, e.g. hidden inside a subquery
                continue

            triple = WitnessTriple(
                subject,
                predicate,
                obj,
                pattern.is_path,
                tuple(
                    var_name(term) if is_var(term) else None
                    for term in (pattern.subject, pattern.predicate, pattern.object)
                ),  # type: ignore
            )
            if triple.key() in seen:
                continue
            seen.add(triple.key())
            triples.append(triple)

        conditions = [
            Condition(
                flt.text,
                {var: row[var] for var in flt.variables if var in row},
            )
            for flt in plan.filters
            if active.issuperset(flt.markers)
        ]

        witnesses.append(
            Witness(
                triples,
                conditions,
                {var: b for var, b in row.items() if not is_marker(var)},
            )
        )

    return witnesses


def select_witnesses(num: int, k: int) -> list[int]:
    # 1-based numbers of the first ceil(k/2) and last floor(k/2) witnesses
    if num <= k:
        return list(range(1, num + 1))
    first = (k + 1) // 2
    last = k // 2
    return list(range(1, first + 1)) + list(range(num - last + 1, num + 1))


def hidden_subquery_patterns(plan: WitnessPlan, rows: list[Row]) -> list[str]:
    # patterns inside subqueries with a variable that no witness binds,
    # because the subquery does not return it
    bound = {var for row in rows for var in row}
    hidden = []
    for pattern in plan.triples:
        if not pattern.in_subquery:
            continue
        terms = [pattern.subject, pattern.object]
        if not pattern.is_path:
            terms.append(pattern.predicate)
        if any(is_var(term) and var_name(term) not in bound for term in terms):
            hidden.append(f"{pattern.subject} {pattern.predicate} {pattern.object}")
    return hidden
