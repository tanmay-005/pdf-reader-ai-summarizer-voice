"""Every file format, the index, and the quality of the search (with the real models)."""

import shutil
from pathlib import Path

import pytest
from conftest import SAMPLES

from rag.loaders import load_file
from rag.vector_store import sync_index

pytestmark = pytest.mark.models


@pytest.mark.parametrize("name, words, place", [
    ("solar_system.txt", "4.6 billion years", {}),
    ("sun.html", "yellow dwarf", {"title": "The Sun - Our Star"}),
    ("planets.csv", "Mercury", {"row": 1}),
    ("missions.json", "Voyager 1", {"record": 1}),
    ("space_data.xlsx", "Moon", {"sheet": "Moons", "row": 2}),
    ("telescopes.docx", "Space Telescopes", {"section": "Space Telescopes"}),
    ("mars_rovers.pptx", "Mars Rovers", {"slide": 1}),
    ("space_report.pdf", "Space Exploration Report", {"page": 1}),
    ("iss_factsheet.pdf", "International Space Station", {"page": 1, "ocr": True}),        # a scan
    ("asteroid_belt.png", "Mars and Ju", {"ocr": True}),                                   # an image
])
def test_a_format_gives_its_text_and_place(name, words, place):
    first = load_file(f"data/{name}")[0]
    assert words in first.text
    assert place.items() <= first.metadata.items()


@pytest.mark.parametrize("backend", ["qdrant", "chroma", "numpy"])
def test_only_changed_files_are_indexed_again(tmp_path, backend):
    docs, index = tmp_path / "docs", tmp_path / "index"
    docs.mkdir()
    (docs / "a.txt").write_text("Mars has two moons.")
    (docs / "b.txt").write_text("Venus has no moons.")

    def sync():
        store, report = sync_index(str(docs), str(index), backend=backend)
        return store, tuple(len(x) for x in (report.new, report.changed, report.deleted))
    assert sync()[1] == (2, 0, 0)
    assert sync()[1] == (0, 0, 0)
    (docs / "a.txt").write_text("Mars has two small moons.")
    (docs / "b.txt").unlink()
    (docs / "c.txt").write_text("Saturn has rings.")
    store, changes = sync()
    assert changes == (1, 1, 1) and len(store) == 2
    assert {Path(m["source"]).name for m in store.all_metadata()} == {"a.txt", "c.txt"}


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    """An index of the 11 sample files, and the results for every test question."""
    from rag.eval_retrieval import score_question
    from rag.evaluation import load_eval_set
    from rag.pipeline import MIN_SCORE, TOP_K
    from rag.retriever import format_source, search
    folder = tmp_path_factory.mktemp("search")
    (folder / "data").mkdir()
    for name in SAMPLES:
        shutil.copy(Path("data") / name, folder / "data" / name)
    store, _ = sync_index(str(folder / "data"), str(folder / "index"))
    questions = load_eval_set()
    found = {q["id"]: [format_source(r.metadata) for r in search(store, q["question"], k=TOP_K, min_score=MIN_SCORE)]
             for q in questions}
    return store, questions, found, score_question


def test_search_quality_does_not_go_down(samples):
    """Measured: 51 of 52 (98%). One more miss is allowed, because another processor can round differently."""
    store, questions, found, score = samples
    asked = [q for q in questions if q["sources"]]
    missed = [q["id"] for q in asked if not score(q, found[q["id"]])["hit"]]
    assert len(asked) == 52 and len(missed) <= 2, missed


def test_a_file_filter_never_leaks(samples):
    from rag.pipeline import MIN_SCORE
    from rag.retriever import search
    store, questions, *_ = samples
    files = sorted({m["source"] for m in store.all_metadata()})
    for q in questions[::4]:
        for source in files[::3]:
            assert {r.metadata["source"] for r in search(store, q["question"], k=4, min_score=MIN_SCORE, sources=[source])} <= {source}
