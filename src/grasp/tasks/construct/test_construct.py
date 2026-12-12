import pytest

import grasp.tasks.construct as construct
from grasp.configs import GraspConfig, KgConfig, KgInfo
from grasp.manager import KgManager
from grasp.sparql.execute import SparqlExecuteException, stream_result
from grasp.sparql.types import Binding, ResultFormat
from grasp.tasks import get_task
from grasp.tasks.construct import (
    ConstructTask,
    format_triples,
    prepare_query,
)
from grasp.tasks.construct.scratch import (
    SAMPLE_GRAPH,
    Triple,
    draft_graph,
    format_ntriples,
    graph_triples,
)
from grasp.utils import FunctionCallException

SAMPLE = """\
<http://s/row/1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://s/City> .
<http://s/row/1> <http://s/name> "Freiburg" .
<http://s/row/1> <http://s/population> "230000.0"^^<http://www.w3.org/2001/XMLSchema#decimal> .
<http://s/row/1> <http://s/founded> "1120-01-01 00:00:00" .
<http://s/row/1> <http://s/country> <http://s/row/2> .
<http://s/row/2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://s/Country> .
<http://s/row/2> <http://s/name> "Germany" .
<http://s/City> <http://www.w3.org/2000/01/rdf-schema#label> "City table" .
"""

OUTPUT = """\
<http://o/city/Freiburg> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://o/City> .
<http://o/city/Freiburg> <http://www.w3.org/2000/01/rdf-schema#label> "Freiburg"@de .
<http://o/city/Freiburg> <http://o/population> "230000"^^<http://www.w3.org/2001/XMLSchema#integer> .
<http://o/city/Freiburg> <http://o/country> <http://o/country/Germany> .
"""

CITIES = """\
PREFIX o: <http://o/>
CONSTRUCT { ?city a o:City ; o:country ?country }
WHERE { ?row a <http://s/City> ; <http://s/country> ?other }"""


class FakeResponse:
    # a streamed N-Triples result
    def __init__(self, text: str) -> None:
        self.text = text

    def iter_lines(self, delimiter: bytes):
        return iter(self.text.encode().split(delimiter))

    def close(self) -> None:
        pass


def parse_ntriples(text: str, max_triples: int | None = None) -> list[Triple]:
    result = stream_result(
        "CONSTRUCT",
        FakeResponse(text),  # type: ignore
        ResultFormat.NTRIPLES,
        sparql_result_max_rows=max_triples,
    )
    return graph_triples(result)


class FakeScratch:
    # keeps the graphs in memory, queries on the sample give a fixed output
    graphs_loaded: dict[str, list[Triple]] = {}
    output = OUTPUT

    def __init__(self, endpoint: str, timeout: float = 60.0) -> None:
        self.endpoint = endpoint

    def graphs(self) -> list[str]:
        return sorted(self.graphs_loaded)

    def construct(
        self,
        sparql: str,
        graphs: list[str],
        max_triples: int | None = None,
    ) -> list[Triple]:
        assert graphs == [SAMPLE_GRAPH]
        if sparql == "CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o }":
            return parse_ntriples(SAMPLE)
        return parse_ntriples(self.output, max_triples)

    def load(self, graph: str, triples: list[Triple], replace: bool = True) -> None:
        self.graphs_loaded[graph] = triples

    def drop(self, graph: str) -> None:
        self.graphs_loaded.pop(graph, None)

    def manager(self, kg: str, graphs: list[str], prefixes=None) -> KgManager:
        return KgManager(
            kg,
            prefixes=prefixes,
            endpoint=self.endpoint,
            params={"default-graph-uri": graphs},
        )


@pytest.fixture
def scratch(monkeypatch):
    FakeScratch.graphs_loaded = {
        SAMPLE_GRAPH: parse_ntriples(SAMPLE),
        draft_graph("old"): parse_ntriples(OUTPUT),
    }
    FakeScratch.output = OUTPUT
    monkeypatch.setattr(construct, "Scratch", FakeScratch)
    return FakeScratch


def config(**kwargs) -> GraspConfig:
    kg = KgConfig(
        kg="source",
        entities=None,
        properties=None,
        literals=None,
        classes=None,
        shapes=None,
        info=KgInfo(endpoint="http://localhost:1"),
    )
    task_kwargs = {
        "construct": {
            "kg": "source",
            "scratch_endpoint": "http://localhost:2",
        }
    }
    return GraspConfig(knowledge_graphs=[kg], task_kwargs=task_kwargs, **kwargs)


def manager() -> KgManager:
    return KgManager("source", endpoint="http://localhost:1")


def call(task, fn_name: str, **args) -> str:
    result = task.call_function(fn_name, args, set(), None)
    return result if isinstance(result, str) else result.formatted


def output_of(task) -> dict:
    output = task.output([])
    assert output is not None
    return output


def test_graph_triples():
    text = (
        '<http://x/s> <http://x/p> "a \\"b\\"\\n\\u00e4" .\n'
        '_:b1 <http://x/p> "1"^^<http://x/int> .\n\n'
        '<http://x/s> <http://x/p> "hi"@en-US .\n'
        "<http://x/s> <http://x/q> <http://x/o> .\n"
        "<http://x/s> <http://x/q> <http://x/o> .\n"
    )
    triples = parse_ntriples(text)
    assert triples == [
        (Binding("uri", "http://x/s"), "http://x/p", Binding("literal", 'a "b"\nä')),
        (
            Binding("bnode", "b1"),
            "http://x/p",
            Binding("literal", "1", datatype="http://x/int"),
        ),
        (
            Binding("uri", "http://x/s"),
            "http://x/p",
            Binding("literal", "hi", lang="en-US"),
        ),
        (Binding("uri", "http://x/s"), "http://x/q", Binding("uri", "http://x/o")),
    ]
    assert parse_ntriples(format_ntriples(triples)) == triples
    # duplicates do not count towards the limit
    assert len(parse_ntriples(text, 4)) == 4
    with pytest.raises(SparqlExecuteException, match="exceeded 3 rows"):
        parse_ntriples(text, 3)


def test_format_triples():
    # 4 triples for each of 60 properties, with long literals
    text = "x" * 200
    triples = parse_ntriples(
        "\n".join(
            f'<http://o/{i}> <http://o/p{j:02}> "{text} {i}" .'
            for i in range(4)
            for j in range(60)
        )
    )
    formatted = format_triples("q", triples)
    lines = formatted.split("\n")
    assert len(lines) == 52
    assert lines[:2] == [
        "Saved query q. On the sample it produces 240 triples for 4 subjects, by "
        "property with subject and object of some triples:",
        '- <http://o/p00>: 4 triples, e.g. <http://o/0> "xxxxxxxxxxxxxxxxxxxxxxxxxxx'
        '...xxxxxxxxxxxxxxxxxxxxxxxxx 0" | <http://o/1> "xxxxxxxxxxxxxxxxxxxxxxxxxxx'
        '...xxxxxxxxxxxxxxxxxxxxxxxxx 1" | <http://o/2> "xxxxxxxxxxxxxxxxxxxxxxxxxxx'
        '...xxxxxxxxxxxxxxxxxxxxxxxxx 2"',
    ]
    assert lines[-1] == "- ... and 10 more"


@pytest.mark.parametrize(
    "sparql, error",
    [
        ("SELECT * WHERE { ?s ?p ?o }", "not a CONSTRUCT query"),
        ("CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o } LIMIT 5", "LIMIT or OFFSET"),
        ("CONSTRUCT { ?s ?p ?o } FROM <http://g> WHERE { ?s ?p ?o }", "FROM"),
        ("CONSTRUCT { ?s ?p ?o } WHERE { GRAPH ?g { ?s ?p ?o } }", "GRAPH"),
        ("CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p", "Failed to parse"),
    ],
)
def test_prepare_query_rejects(sparql: str, error: str):
    with pytest.raises(FunctionCallException, match=error):
        prepare_query(manager(), sparql)


def test_prepare_query():
    # a limit in a subquery is fine
    sparql = (
        "PREFIX o: <http://o/> CONSTRUCT { ?s o:p ?o } WHERE "
        "{ { SELECT ?s ?o WHERE { ?s <http://s/name> ?o } LIMIT 3 } }"
    )
    prepare_query(manager(), sparql)


def test_construct_task(scratch, monkeypatch):
    monkeypatch.setenv("GRASP_SCRATCH_ACCESS_TOKEN", "token")
    task = get_task("construct", [manager()], config())
    assert isinstance(task, ConstructTask)
    assert task.setup("Remodel.") == (
        "Remodel.\n\nClasses of the knowledge graph with their number of "
        "instances in the sample:\n- <http://s/City>: 1\n- <http://s/Country>: 1"
    )
    # outputs of earlier runs are gone
    assert scratch.graphs_loaded == {SAMPLE_GRAPH: parse_ntriples(SAMPLE)}
    assert task.output([]) is None

    with pytest.raises(FunctionCallException, match="no saved queries"):
        call(task, "submit_construct")
    with pytest.raises(FunctionCallException, match="letters, digits"):
        call(task, "test_construct", name="my query", sparql=CITIES)

    result = call(task, "test_construct", name="cities", sparql=CITIES)
    assert result.startswith(
        "Saved query cities. On the sample it produces 4 triples for 1 subjects"
    )
    assert scratch.graphs_loaded[draft_graph("cities")] == parse_ntriples(OUTPUT)
    assert call(task, "list_constructs") == (
        "Saved queries:\n- cities: 4 triples on the sample"
    )
    assert CITIES in call(task, "get_construct", name="cities")
    assert not output_of(task)["submitted"]

    # a failed test keeps the saved query
    scratch.output = ""
    with pytest.raises(FunctionCallException, match="no triples"):
        call(task, "test_construct", name="cities", sparql=CITIES)
    scratch.output = "<http://o/a b> <http://o/p> <http://o/c> .\n"
    with pytest.raises(FunctionCallException, match="Invalid N-Triples line"):
        call(task, "test_construct", name="cities", sparql=CITIES)
    assert len(task.drafts["cities"].triples) == 4

    assert call(task, "submit_construct") == "Submitted 1 queries"
    assert task.done("submit_construct")
    output = output_of(task)
    assert output["submitted"]
    assert output["queries"] == [{"name": "cities", "sparql": CITIES, "triples": 4}]

    # a change needs a new submission
    scratch.output = OUTPUT
    call(task, "test_construct", name="countries", sparql=CITIES)
    assert not task.done("submit_construct")
    assert call(task, "remove_construct", name="countries") == "Removed query countries"
    assert draft_graph("countries") not in scratch.graphs_loaded
    with pytest.raises(FunctionCallException, match="No saved query countries"):
        call(task, "get_construct", name="countries")


def test_too_many_triples(scratch, monkeypatch):
    # an output too large for the scratch server is not stored
    monkeypatch.setenv("GRASP_SCRATCH_ACCESS_TOKEN", "token")
    monkeypatch.setattr(construct, "MAX_TRIPLES", 3)
    task = get_task("construct", [manager()], config())
    assert isinstance(task, ConstructTask)
    task.setup("Remodel.")
    with pytest.raises(FunctionCallException) as error:
        call(task, "test_construct", name="cities", sparql=CITIES)
    assert str(error.value) == (
        "The query failed on the sample:\nSPARQL result exceeded 3 rows"
    )
    assert draft_graph("cities") not in scratch.graphs_loaded
    assert not task.drafts


def test_submit_in_last_step(scratch, monkeypatch):
    monkeypatch.setenv("GRASP_SCRATCH_ACCESS_TOKEN", "token")
    task = get_task("construct", [manager()], config())
    task.setup("Remodel.")
    call(task, "test_construct", name="cities", sparql=CITIES)
    assert task.limit_functions() == ["submit_construct"]
    task.last_step = True
    call(task, "submit_construct")
    assert task.done("submit_construct")


def test_setup_without_sample(scratch, monkeypatch):
    monkeypatch.setenv("GRASP_SCRATCH_ACCESS_TOKEN", "token")
    scratch.graphs_loaded = {}
    task = get_task("construct", [manager()], config())
    with pytest.raises(ValueError, match="No sample"):
        task.setup("Remodel.")
