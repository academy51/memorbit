from pathlib import Path

import memorbit


def test_reference_page_lists_everything_public():
    page = (Path(__file__).parent.parent / "docs" / "reference.md").read_text(encoding="utf-8")
    listed = {line.removeprefix("::: memorbit.") for line in page.splitlines()}
    # Store is only the shared base of the built-in backends.
    assert set(memorbit.__all__) - listed == {"Store"}
