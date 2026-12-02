import os
from typing import Any

import requests

from grasp.manager import KgManager
from grasp.sparql.types import AskResult, Binding, GraphResult, SelectResult
from grasp.sparql.utils import escape_literal

# graphs on the scratch server, the sample of the knowledge graph and one
# graph with the output of each query
GRAPHS = "http://grasp.cs.uni-freiburg.de/construct/"
SAMPLE_GRAPH = GRAPHS + "sample"

ACCESS_TOKEN_ENV = "GRASP_SCRATCH_ACCESS_TOKEN"

# with the predicate as IRI
Triple = tuple[Binding, str, Binding]


def draft_graph(name: str) -> str:
    return f"{GRAPHS}draft/{name}"


def graph_triples(result: SelectResult | AskResult | GraphResult) -> list[Triple]:
    assert isinstance(result, GraphResult)
    return [(subj, prop.value, obj) for subj, prop, obj in result.triples]


def format_term(term: Binding) -> str:
    if term.typ == "literal":
        term = Binding("literal", escape_literal(term.value), term.datatype, term.lang)
    return term.sparql()


def format_ntriples(triples: list[Triple]) -> str:
    return "".join(
        f"{format_term(subj)} <{prop}> {format_term(obj)} .\n"
        for subj, prop, obj in triples
    )


def check_response(response: requests.Response) -> None:
    if response.ok:
        return

    try:
        message = response.json()["exception"]
    except Exception:
        message = response.text[:1000]
    raise RuntimeError(f"Status {response.status_code}: {message}")


def construct(
    manager: KgManager,
    sparql: str,
    timeout: float,
) -> requests.Response:
    # the streamed result of a CONSTRUCT query on a knowledge graph as
    # N-Triples, without a timeout for QLever, which rejects timeouts above
    # the one of the server
    params: dict[str, Any] = dict(manager.params)
    response = requests.post(
        manager.endpoint,
        data={**params, "query": manager.fix_prefixes(sparql)},
        headers={
            "Accept": "application/n-triples",
            "User-Agent": "grasp-rdf",
            **manager.headers,
        },
        timeout=(6.0, timeout),
        auth=manager.auth,
        stream=True,
    )
    check_response(response)
    response.encoding = "utf-8"
    return response


class Scratch:
    # QLever server for the sample and the output of the queries on it,
    # written to with its access token
    def __init__(self, endpoint: str, timeout: float = 60.0) -> None:
        self.endpoint = endpoint
        self.timeout = timeout
        token = os.getenv(ACCESS_TOKEN_ENV)
        if token is None:
            raise ValueError(
                f"Set {ACCESS_TOKEN_ENV} to the access token of the scratch "
                f"server at {endpoint}"
            )
        self.token = token

    def manager(
        self,
        kg: str,
        graphs: list[str],
        prefixes: dict[str, str] | None = None,
    ) -> KgManager:
        # queries see the union of the given graphs, the default graph of
        # QLever is the union of all graphs
        return KgManager(
            kg,
            prefixes=prefixes,
            endpoint=self.endpoint,
            params={"default-graph-uri": graphs},
        )

    def construct(
        self,
        sparql: str,
        graphs: list[str],
        max_triples: int | None = None,
    ) -> list[Triple]:
        # a larger result is not read
        result = self.manager("scratch", graphs).execute_sparql(
            sparql,
            request_timeout=(6.0, self.timeout),
            read_timeout=self.timeout,
            sparql_result_max_rows=max_triples,
        )
        return graph_triples(result)

    def ask(self, sparql: str, graphs: list[str]) -> bool:
        result = self.manager("scratch", graphs).execute_sparql(
            sparql,
            request_timeout=(6.0, self.timeout),
            read_timeout=self.timeout,
        )
        assert isinstance(result, AskResult)
        return result.boolean

    def load(self, graph: str, triples: list[Triple], replace: bool = True) -> None:
        # with the graph store protocol, blank nodes in the template of an
        # INSERT are shared between all solutions in QLever
        response = requests.request(
            "PUT" if replace else "POST",
            self.endpoint,
            params={"graph": graph, "access-token": self.token},
            data=format_ntriples(triples).encode(),
            headers={"Content-Type": "application/n-triples"},
            timeout=self.timeout,
        )
        check_response(response)

    def update(self, sparql: str) -> None:
        response = requests.post(
            self.endpoint,
            data={"update": sparql, "access-token": self.token},
            timeout=self.timeout,
        )
        check_response(response)

    def drop(self, graph: str) -> None:
        self.update(f"DROP SILENT GRAPH <{graph}>")

    def graphs(self) -> list[str]:
        result = self.manager("scratch", []).execute_sparql(
            "SELECT DISTINCT ?g WHERE { GRAPH ?g { ?s ?p ?o } }",
            request_timeout=(6.0, self.timeout),
            read_timeout=self.timeout,
        )
        return sorted(
            row["g"].value
            for row in result.rows()  # type: ignore
            if row["g"].value.startswith(GRAPHS)
        )
