from grasp.provenance.explain import format_trace_item


def item(status: str, shown: int | None = None, used: int | None = None) -> dict:
    data: dict = {"written": "wd:Q1", "label": "universe", "status": status}
    if shown is not None:
        data["shown_by"] = {"step": shown, "tool": "search_entity"}
    if used is not None:
        data["first_used_by"] = {"step": used, "tool": "execute"}
    return data


def test_format_trace_item():
    assert format_trace_item(item("retrieved", 1, 3)) == (
        "universe (wd:Q1): shown in step 1 by search_entity, "
        "first used in step 3 by execute"
    )
    assert format_trace_item(item("verified", 4, 2)) == (
        "universe (wd:Q1): first used in step 2 by execute before it was shown, "
        "then shown in step 4 by search_entity"
    )
    assert format_trace_item(item("unverified", used=2)) == (
        "universe (wd:Q1): never shown by a function call, "
        "first used in step 2 by execute"
    )
    assert format_trace_item(item("noted")) == (
        "universe (wd:Q1): never shown by a function call, but in the notes"
    )
