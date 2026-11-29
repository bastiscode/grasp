import os
import re
from typing import Any

import requests

from grasp.manager import KgManager
from grasp.sparql.types import AskResult, Binding
from grasp.sparql.utils import NT_TRIPLE, escape_literal, parse_ntriples_term

# graphs on the scratch server, the sample of the knowledge graph and one
# graph with the output of each query
GRAPHS = "http://grasp.cs.uni-freiburg.de/construct/"
SAMPLE_GRAPH = GRAPHS + "sample"

ACCESS_TOKEN_ENV = "GRASP_SCRATCH_ACCESS_TOKEN"

Triple = tuple[Binding, str, Binding]

# characters not allowed in IRIs
INVALID_IRI = re.compile(r'[\x00-\x20<>"{}|^`\\]')


def draft_graph(name: str) -> str:
    return f"{GRAPHS}draft/{name}"


def read_triples(
    response: requests.Response,
    max_triples: int | None = None,
) -> list[Triple]:
    # the distinct triples of an N-Triples result, read as a stream up to
    # the limit, which duplicates count towards
    triples: dict[Triple, None] = {}
    num_lines = 0
    try:
        # line breaks within N-Triples terms are escaped
        for line in response.iter_lines(delimiter=b"\n"):
            line = line.decode().strip()
            if not line:
                continue

            num_lines += 1
            if max_triples is not None and num_lines > max_triples:
                raise ValueError(
                    f"It produces more than {max_triples:,} triples, which "
                    "usually means a cross product"
                )

            match = NT_TRIPLE.match(line)
            if match is None:
                raise ValueError(f"Invalid N-Triples line: {line}")

            subj, prop, obj = (
                Binding.from_dict(parse_ntriples_term(term)) for term in match.groups()
            )
            if prop.typ != "uri":
                raise ValueError(f"Predicate is not an IRI: {line}")
            triples[(subj, prop.value, obj)] = None

    finally:
        response.close()

    return list(triples)


def format_term(term: Binding) -> str:
    if term.typ == "literal":
        term = Binding("literal", escape_literal(term.value), term.datatype, term.lang)
    return term.sparql()


def format_ntriples(triples: list[Triple]) -> str:
    return "".join(
        f"{format_term(subj)} <{prop}> {format_term(obj)} .\n"
        for subj, prop, obj in triples
    )


def invalid_iris(triples: list[Triple]) -> list[str]:
    invalid = set()
    for subj, prop, obj in triples:
        iris = [term.value for term in (subj, obj) if term.typ == "uri"]
        invalid.update(iri for iri in [*iris, prop] if INVALID_IRI.search(iri))
    return sorted(invalid)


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
    stream: bool = False,
) -> requests.Response:
    # the result of a CONSTRUCT query on a knowledge graph as N-Triples
    params: dict[str, Any] = dict(manager.params)
    if manager.backend == "qlever" and not stream:
        # streamed results of long queries run up to the timeout of the
        # server, QLever rejects timeouts above it
        params["timeout"] = f"{round(timeout)}s"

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
        stream=stream,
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
        # streamed, a larger result is not read
        manager = self.manager("scratch", graphs)
        response = construct(manager, sparql, self.timeout, stream=True)
        return read_triples(response, max_triples)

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
