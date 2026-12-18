import re
from collections import Counter
from dataclasses import dataclass
from logging import Logger
from typing import Any

from pydantic import BaseModel, Field

from grasp.configs import GraspConfig
from grasp.functions import execute_sparql
from grasp.manager import KgManager, find_manager
from grasp.model import FunctionDefinition, Message, ToolCallResult
from grasp.sparql.utils import (
    find,
    parse_prefixes,
    parse_string,
    query_type,
)
from grasp.tasks.base import GraspTask
from grasp.tasks.construct.sample import RDF_TYPE, SampleConfig
from grasp.tasks.construct.scratch import (
    SAMPLE_GRAPH,
    Scratch,
    Triple,
    construct,
    draft_graph,
)
from grasp.utils import FunctionCallException, clip, format_list

NAME = re.compile(r"[A-Za-z0-9_-]+")

MAX_EXAMPLES = 3
# characters of a subject or object in examples
MAX_TERM = 60
MAX_LINES = 50

# outputs on the sample with more triples are not read, they are too large
# to store on the scratch server
MAX_TRIPLES = 2_000_000


class ConstructConfig(BaseModel):
    # task_kwargs of construct: the knowledge graph to remodel and the
    # QLever server for the sample and the output of the queries on it
    kg: str
    scratch_endpoint: str
    sample: SampleConfig = SampleConfig()
    # for a query on the sample and on the full knowledge graph, in seconds
    timeout: float = 60.0
    full_timeout: float = 600.0


def construct_config(config: GraspConfig) -> ConstructConfig:
    return ConstructConfig(**config.task_kwargs.get("construct", {}))


class TestConstructArgs(BaseModel):
    name: str = Field(
        description="Short name of the query, with letters, digits, - and _ only"
    )
    sparql: str = Field(description="The SPARQL CONSTRUCT query")


class NameArgs(BaseModel):
    name: str = Field(description="Name of the saved query")


class ExecuteOutputArgs(BaseModel):
    sparql: str = Field(description="The SPARQL query to execute")


def execute_output_definition() -> FunctionDefinition:
    return FunctionDefinition(
        "execute_output",
        """\
Execute a SPARQL query on the output of the saved CONSTRUCT \
queries, as produced by their last tests on the sample of the knowledge graph. \
The outputs of all queries form one graph.

Use it to verify the output as a whole, for example whether links between \
entities from different queries resolve, how many entities of a class there \
are, or which values a property has.""",
        ExecuteOutputArgs,
    )


def functions() -> list[FunctionDefinition]:
    return [
        FunctionDefinition(
            "test_construct",
            """\
Run a SPARQL CONSTRUCT query on the sample of the knowledge graph and save it \
under the given name together with its output. Testing a query under an \
existing name replaces the query and its output. A query that fails or \
produces no triples is not saved.

Returns a summary of the produced triples. The query has to run on the full \
knowledge graph later, so it must not have a LIMIT, and it cannot have FROM \
or GRAPH clauses.""",
            TestConstructArgs,
        ),
        execute_output_definition(),
        FunctionDefinition(
            "list_constructs",
            "List the saved queries with the size of their outputs.",
        ),
        FunctionDefinition(
            "get_construct",
            "Get the text of a saved query.",
            NameArgs,
        ),
        FunctionDefinition(
            "remove_construct",
            "Remove a saved query and its output.",
            NameArgs,
        ),
        FunctionDefinition(
            "submit_construct",
            "Submit all saved queries as the final result.",
        ),
    ]


def system_information(kg: str, others: list[str]) -> str:
    info = f"""\
You are an RDF modeling assistant. Your task is to remodel the knowledge graph \
"{kg}" as a well-formed and semantically meaningful knowledge graph, by writing \
one or more SPARQL CONSTRUCT queries that produce the new graph from it. The \
knowledge graph may have been converted from other data with little modeling, \
or already be modeled in parts. Where it already models something well, keep or refine that. Together, the \
queries should carry over all of its information. The form it has there is \
not to be kept: datatypes, names, keys and references given as strings often \
stem from the format of the original data and not from what the data means.

You should follow a step-by-step approach:
1. Explore the knowledge graph with the available functions. Find out which \
classes and properties exist, what the values look like, how missing values \
are marked, and how entities refer to each other.
2. Design the new model: which entities exist and what their classes are, \
how their IRIs are built from stable identifiers in a namespace that fits \
the domain, which properties they have, which values are links to other \
entities, and which values are entities of their own.
3. Write the queries and test each one with test_construct. Tests run on a \
sample of the knowledge graph, which has some instances of every class \
together with what they link to. Inspect the output of all saved queries with \
execute_output, and fix what you find.
4. Submit the saved queries with submit_construct once they are complete. \
They are then run on the full knowledge graph."""
    if others:
        info += f"""

The other knowledge graphs ({", ".join(others)}) provide existing vocabulary \
for the new model. Before you define a class or property, search them for one \
with the same meaning, and use it under its IRI wherever its definition, \
domain and range fit. Define your own classes and properties only for what \
they do not cover, and relate these to existing ones where possible, e.g. \
with rdfs:subClassOf or rdfs:subPropertyOf. Do not use one general existing \
property for relations with different meanings, their distinction is \
information as well. The CONSTRUCT queries themselves \
only read from {kg}."""
    return info


def rules(shapes: bool, qlever: bool) -> list[str]:
    rules = [
        "Give every entity an rdf:type and an rdfs:label, but never make the "
        "label a precondition for its other triples.",
        "Where a value can be missing for an entity, produce it independently, "
        "e.g. with OPTIONAL, so that it does not suppress the other triples of "
        "the entity. Never output a marker for a missing value as a value.",
        "Model references to other entities as links to their IRIs, not as "
        "literals. A value that names a thing which several entities share or "
        "which can have properties of its own is such an entity, also if the "
        "knowledge graph only has it as a string.",
        "Name classes and properties after what they mean, so that a triple "
        "reads correctly from subject to object. Verify the name and direction "
        "of each property on some of its triples in the output.",
        "Build the IRIs of an entity type in exactly the same way in every "
        "query, and use the same properties and namespace for the same concept "
        "across queries, so that the outputs combine into one graph. Encode "
        "values within IRIs, e.g. with ENCODE_FOR_URI.",
        "Give literals the datatype that fits what they mean, which can "
        "differ from the one in the knowledge graph, e.g. xsd:integer for a "
        "count, xsd:gYear for a year or xsd:date for a date. Keep information "
        "that only the name of a property carries, like a unit, currency or "
        "scale.",
        "Describe the classes and properties that you define yourself, at "
        "least with an rdfs:label each. A query with an empty WHERE clause "
        "can produce such triples.",
        "Do not rely on specific instances being part of the sample, queries "
        "have to work on the full knowledge graph.",
        "Bind each variable only once in a query, and combine alternative "
        "values with COALESCE instead of binding the same variable again.",
        "A string that holds a list of several values can stay one literal "
        "where splitting it is not reliably possible.",
        "Your only budget are the steps and the time shown after function "
        "calls. There is no limit on tokens or on the length of the "
        "conversation, so use the remaining steps to complete the queries.",
    ]
    if qlever:
        rules.append(
            "The knowledge graph runs on QLever, where a FILTER inside an "
            "OPTIONAL does not see variables bound outside of it. Use BIND "
            "or a condition in the enclosing group instead."
        )
    if shapes:
        rules.append(
            "Use get_class_shape to see all properties of a class with their "
            "values and targets, it is cheaper than listing them with SPARQL."
        )
    return rules


@dataclass
class Draft:
    sparql: str
    triples: list[Triple]


def prepare_query(manager: KgManager, sparql: str) -> Draft:
    # checks that the query can run unchanged on the sample and on the
    # full knowledge graph
    try:
        sparql = manager.fix_prefixes(sparql)
        parse, _ = parse_string(sparql, manager.sparql_parser)
    except Exception as e:
        raise FunctionCallException(f"Failed to parse the query:\n{e}") from e

    if query_type(sparql, manager.sparql_parser) != "construct":
        raise FunctionCallException("The query is not a CONSTRUCT query")

    query = find(parse, "ConstructQuery")
    assert query is not None
    limit = None
    for child in query["children"]:
        if child["name"] == "DatasetClauseOptional" and child.get("children"):
            raise FunctionCallException("The query must not have FROM clauses")
        elif child["name"] == "SolutionModifier":
            limit = find(child, "LimitOffsetClausesOptional")
    if limit is not None and limit.get("children"):
        raise FunctionCallException(
            "The query must not have a LIMIT or OFFSET, it has to cover all "
            "of the knowledge graph"
        )
    if find(parse, "GraphGraphPattern") is not None:
        raise FunctionCallException("The query must not have GRAPH clauses")

    return Draft(sparql, [])


def output_manager(
    scratch: Scratch,
    manager: KgManager,
    queries: dict[str, str],
) -> KgManager:
    # for queries over the outputs of the given queries on the sample,
    # with the prefixes of the queries
    prefixes = dict(manager.kg_prefixes)
    for sparql in queries.values():
        parse, _ = parse_string(sparql, manager.sparql_parser)
        prefixes.update(parse_prefixes(find(parse, "Prologue")))

    return scratch.manager(
        "output",
        [draft_graph(name) for name in queries],
        prefixes,
    )


def execute_output(
    output: KgManager,
    config: GraspConfig,
    fn_args: dict,
) -> ToolCallResult:
    sparql = ExecuteOutputArgs.model_validate(fn_args).sparql
    result = execute_sparql(
        [output],
        output.kg,
        sparql,
        config.execute_max_rows,
        config.execute_max_columns,
        request_timeout=config.sparql_request_timeout,
        read_timeout=config.sparql_read_timeout,
    )
    return result.tool_result()


def capped(lines: list[str]) -> str:
    if not lines:
        return "None"
    more = len(lines) - MAX_LINES
    if more > 0:
        lines = lines[:MAX_LINES] + [f"... and {more:,} more"]
    return format_list(lines)


def format_triples(name: str, triples: list[Triple]) -> str:
    subjects = {subj for subj, _, _ in triples}
    counts = Counter(prop for _, prop, _ in triples)
    examples: dict[str, list[str]] = {}
    for subj, prop, obj in triples:
        prop_examples = examples.setdefault(prop, [])
        if len(prop_examples) < MAX_EXAMPLES:
            prop_examples.append(
                f"{clip(subj.sparql(), MAX_TERM)} {clip(obj.sparql(), MAX_TERM)}"
            )

    lines = [
        f"<{prop}>: {count:,} triples, e.g. " + " | ".join(examples[prop])
        for prop, count in sorted(counts.items())
    ]
    return f"""\
Saved query {name}. On the sample it produces {len(triples):,} triples for \
{len(subjects):,} subjects, by property with subject and object of some triples:
{capped(lines)}"""


class ConstructTask(GraspTask):
    name = "construct"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.construct_config = construct_config(self.config)
        self.manager = find_manager(self.managers, self.construct_config.kg)
        self.scratch = Scratch(
            self.construct_config.scratch_endpoint,
            self.construct_config.timeout,
        )
        self.others = [manager for manager in self.managers if manager != self.manager]
        self.drafts: dict[str, Draft] = {}
        self.output_manager: KgManager | None = None
        self.submitted = False

    def system_information(self) -> str:
        others = [manager.kg for manager in self.others]
        return system_information(self.manager.kg, others)

    def rules(self) -> list[str]:
        return rules(
            self.manager.shapes is not None,
            self.manager.backend == "qlever",
        )

    def function_definitions(self) -> list[FunctionDefinition]:
        return functions()

    def setup(self, input: Any) -> str:
        # starts without outputs of earlier runs
        graphs = self.scratch.graphs()
        if SAMPLE_GRAPH not in graphs:
            raise ValueError(
                f"No sample of {self.manager.kg} on the scratch server at "
                f"{self.scratch.endpoint}, build it first"
            )
        for graph in graphs:
            if graph != SAMPLE_GRAPH:
                self.scratch.drop(graph)

        sample = self.scratch.construct(
            "CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o }",
            [SAMPLE_GRAPH],
        )
        counts = Counter(obj.value for _, prop, obj in sample if prop == RDF_TYPE)
        classes = format_list(
            f"<{cls}>: {count:,}" for cls, count in sorted(counts.items())
        )
        return f"""\
{super().setup(input)}

Classes of the knowledge graph with their number of instances in the sample:
{classes}"""

    def get_draft(self, fn_args: dict) -> tuple[str, Draft]:
        name = NameArgs.model_validate(fn_args).name
        if name not in self.drafts:
            raise FunctionCallException(
                f"No saved query {name}, saved are: {', '.join(self.drafts) or 'none'}"
            )
        return name, self.drafts[name]

    def test_construct(self, fn_args: dict) -> str:
        args = TestConstructArgs.model_validate(fn_args)
        if NAME.fullmatch(args.name) is None:
            raise FunctionCallException(
                "The name can only have letters, digits, - and _"
            )

        draft = prepare_query(self.manager, args.sparql)
        try:
            draft.triples = self.scratch.construct(
                draft.sparql,
                [SAMPLE_GRAPH],
                MAX_TRIPLES,
            )
        except Exception as e:
            raise FunctionCallException(f"The query failed on the sample:\n{e}") from e

        if not draft.triples:
            raise FunctionCallException("The query produces no triples on the sample")

        self.scratch.load(draft_graph(args.name), draft.triples)
        self.drafts[args.name] = draft
        self.output_manager = None
        self.submitted = False
        return format_triples(args.name, draft.triples)

    def submit_construct(self) -> str:
        if not self.drafts:
            raise FunctionCallException("There are no saved queries to submit")

        self.submitted = True
        return f"Submitted {len(self.drafts):,} queries"

    def call_function(
        self,
        fn_name: str,
        fn_args: dict,
        known: set[str],
        example_indices: dict | None,
    ) -> str | ToolCallResult:
        if fn_name == "test_construct":
            return self.test_construct(fn_args)

        elif fn_name == "submit_construct":
            return self.submit_construct()

        elif fn_name == "execute_output":
            if not self.drafts:
                raise FunctionCallException("There are no saved queries yet")
            if self.output_manager is None:
                self.output_manager = output_manager(
                    self.scratch,
                    self.manager,
                    {name: draft.sparql for name, draft in self.drafts.items()},
                )
            return execute_output(self.output_manager, self.config, fn_args)

        elif fn_name == "list_constructs":
            if not self.drafts:
                return "No saved queries"
            return "Saved queries:\n" + format_list(
                f"{name}: {len(draft.triples):,} triples on the sample"
                for name, draft in self.drafts.items()
            )

        elif fn_name == "get_construct":
            name, draft = self.get_draft(fn_args)
            return f"Query {name}:\n```sparql\n{draft.sparql}\n```"

        elif fn_name == "remove_construct":
            name, _ = self.get_draft(fn_args)
            self.scratch.drop(draft_graph(name))
            self.drafts.pop(name)
            self.output_manager = None
            self.submitted = False
            return f"Removed query {name}"

        raise ValueError(f"Unknown function {fn_name}")

    def done(self, fn_name: str) -> bool:
        return fn_name == "submit_construct" and self.submitted

    def limit_message(self) -> str:
        return (
            "The step or time limit is reached. You have one last step, "
            "submit the saved queries now."
        )

    def limit_functions(self) -> list[str] | None:
        return ["submit_construct"]

    def output(self, messages: list[Message]) -> dict | None:
        if not self.drafts:
            return None

        queries = [
            {"name": name, "sparql": draft.sparql, "triples": len(draft.triples)}
            for name, draft in self.drafts.items()
        ]
        return {
            "type": "output",
            "kg": self.manager.kg,
            # the saved queries are kept if a run ends without submitting
            "submitted": self.submitted,
            "queries": queries,
            "formatted": format_queries(queries),
        }


def format_queries(queries: list[dict]) -> str:
    return "\n\n".join(
        f"Query {query['name']} ({query['triples']:,} triples on the sample):\n"
        f"```sparql\n{query['sparql']}\n```"
        for query in queries
    )


def materialize(
    manager: KgManager,
    queries: list[dict],
    path: str,
    timeout: float,
    logger: Logger,
) -> None:
    # runs the queries on the full knowledge graph, their outputs as
    # N-Triples in one file
    with open(path, "wb") as out:
        for query in queries:
            num_triples = 0
            response = construct(manager, query["sparql"], timeout)
            for chunk in response.iter_content(chunk_size=1 << 20):
                out.write(chunk)
                num_triples += chunk.count(b"\n")
            logger.info(f"Query {query['name']} produced {num_triples:,} triples")
