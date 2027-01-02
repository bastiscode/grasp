import json
import os
from pathlib import Path

import pytest

from grasp.build.data import get_data, prepare_items
from grasp.utils import link


def uri(value: str) -> dict:
    return {"type": "uri", "value": value}


def literal(value: str) -> dict:
    return {"type": "literal", "value": value}


def test_unknown_tags_are_dropped():
    bindings = [
        {
            "id": uri("http://example.org/legalities"),
            "value": literal("legalities"),
            "tags": literal("main"),
        },
        {
            "id": uri("http://example.org/legalities"),
            "value": literal("legality"),
            "tags": literal("alias"),
        },
        {
            "id": uri("http://example.org/sets"),
            "value": literal("sets"),
            "tags": literal("main,alias"),
        },
    ]
    items = list(prepare_items(iter(bindings), {}, None))  # type: ignore
    assert items == [
        {
            "identifier": "http://example.org/legalities",
            "fields": [
                {"type": "text", "value": "legalities", "tags": ["main"]},
                {"type": "text", "value": "legality", "tags": []},
            ],
        },
        {
            "identifier": "http://example.org/sets",
            "fields": [{"type": "text", "value": "sets", "tags": ["main"]}],
        },
    ]


def test_ids_of_wrong_type_are_skipped():
    bindings = [
        {"id": uri("http://example.org/a"), "value": literal("a")},
        {"id": {"type": "bnode", "value": "b0"}, "value": literal("blank")},
        {"id": literal("x"), "value": literal("x")},
        {"id": uri("http://example.org/b"), "value": literal("b")},
    ]
    items = list(prepare_items(iter(bindings), {}, None, id_type="uri"))  # type: ignore
    assert [item["identifier"] for item in items] == [
        "http://example.org/a",
        "http://example.org/b",
    ]

    items = list(prepare_items(iter(bindings), {}, None, id_type="literal"))  # type: ignore
    assert [item["identifier"] for item in items] == ['"x"']


def test_index_sparql_matches_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GRASP_INDEX_DIR", str(tmp_path))
    index_dir = tmp_path / "ex" / "entities"
    index_dir.mkdir(parents=True)
    index_sparql = index_dir / "index.sparql"
    setup_sparql = index_dir / "index.2027-01-01_00-00-00.sparql"
    setup_sparql.write_text("setup query")
    link(str(setup_sparql), str(index_sparql))

    results = tmp_path / "results.json"
    binding = {"id": uri("http://example.org/a"), "value": literal("a")}
    results.write_text(json.dumps({"results": {"bindings": [binding]}}))

    def run(sparql: str | None = None, overwrite: bool = False) -> None:
        get_data(
            "ex",
            "entities",
            index_sparql=sparql,
            data_file=str(results),
            overwrite=overwrite,
        )

    # the query of the setup is used, its link stays
    run()
    assert os.path.islink(index_sparql)

    # data exists already, so the new query is not used
    run("new query")
    assert index_sparql.read_text() == "setup query"

    # new data, but the file of the setup stays unchanged
    run("new query", overwrite=True)
    assert index_sparql.read_text() == "new query"
    assert not os.path.islink(index_sparql)
    assert setup_sparql.read_text() == "setup query"
