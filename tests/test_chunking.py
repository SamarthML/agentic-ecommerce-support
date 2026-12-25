"""Tests for app/rag/chunking.py and for the policy documents it reads."""

import dataclasses
import re
from datetime import date
from pathlib import Path

import pytest

from app.db.seed import build_orders
from app.rag.chunking import (
    Chunk,
    load_chunks,
    slugify,
    split_markdown,
)
from app.rules.eligibility import ELECTRONICS_RETURN_DAYS, STANDARD_RETURN_DAYS

MAX_CHUNK_WORDS = 150  # about 195 tokens at ~1.3 tokens per word, safely under 256

EXPECTED_COUNTS: dict[str, int] = {
    "products.md": 6,
    "returns.md": 6,
    "shipping.md": 5,
    "warranty.md": 5,
}

CATEGORY_HEADINGS: set[str] = {"Shoes", "Clothing", "Electronics", "Home", "Accessories"}


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    return load_chunks()


def chunk_by_id(chunks: list[Chunk], chunk_id: str) -> Chunk:
    matches = [chunk for chunk in chunks if chunk.chunk_id == chunk_id]
    assert len(matches) == 1, f"expected exactly one chunk {chunk_id!r}"
    return matches[0]


def days_mentioned(text: str) -> set[int]:
    """Every number N written as 'N days' in the text."""
    return {int(number) for number in re.findall(r"(\d+)\s+days?\b", text)}


# --- Counts and IDs ----------------------------------------------------------

def test_total_chunk_count(chunks: list[Chunk]) -> None:
    assert len(chunks) == sum(EXPECTED_COUNTS.values()) == 22


def test_chunk_count_per_document(chunks: list[Chunk]) -> None:
    counts: dict[str, int] = {}
    for chunk in chunks:
        counts[chunk.source] = counts.get(chunk.source, 0) + 1
    assert counts == EXPECTED_COUNTS


def test_chunk_ids_are_unique(chunks: list[Chunk]) -> None:
    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_ids_are_stable_across_loads(chunks: list[Chunk]) -> None:
    assert load_chunks() == chunks


def test_known_chunk_ids_exist(chunks: list[Chunk]) -> None:
    ids = {chunk.chunk_id for chunk in chunks}
    for expected in (
        "returns#return-windows",
        "returns#final-sale-items",
        "returns#how-refunds-are-approved",
        "shipping#late-orders",
        "warranty#final-sale-items",
        "products#electronics",
    ):
        assert expected in ids


def test_chunk_id_does_not_depend_on_section_position() -> None:
    before = split_markdown("doc.md", "# T\n## A\nx\n## B\ny\n")
    after = split_markdown("doc.md", "# T\n## New\nz\n## A\nx\n## B\ny\n")
    assert {c.chunk_id for c in before} <= {c.chunk_id for c in after}


def test_slugify() -> None:
    assert slugify("Final-sale items") == "final-sale-items"
    assert slugify("  Warranty or return? ") == "warranty-or-return"


# --- Source, title, heading and text ----------------------------------------

def test_known_chunk_has_correct_metadata(chunks: list[Chunk]) -> None:
    chunk = chunk_by_id(chunks, "returns#return-windows")
    assert chunk.source == "returns.md"
    assert chunk.title == "Returns Policy"
    assert chunk.heading == "Return windows"


def test_chunk_id_matches_source_and_heading(chunks: list[Chunk]) -> None:
    for chunk in chunks:
        assert chunk.chunk_id == f"{Path(chunk.source).stem}#{slugify(chunk.heading)}"


def test_text_starts_with_title_and_heading(chunks: list[Chunk]) -> None:
    for chunk in chunks:
        assert chunk.text.startswith(f"{chunk.title} > {chunk.heading}\n\n")


def test_no_chunk_is_too_long(chunks: list[Chunk]) -> None:
    for chunk in chunks:
        assert len(chunk.text.split()) <= MAX_CHUNK_WORDS, chunk.chunk_id


def test_chunks_are_frozen(chunks: list[Chunk]) -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        chunks[0].text = "changed"  # type: ignore[misc]


# --- Splitting rules (on strings, no files) ----------------------------------

def test_empty_sections_are_skipped() -> None:
    markdown = "# Title\n\n## Empty\n\n   \n## Full\nSome text.\n## Also empty\n"
    result = split_markdown("doc.md", markdown)
    assert [chunk.heading for chunk in result] == ["Full"]


def test_level_three_heading_stays_in_its_section() -> None:
    result = split_markdown("doc.md", "# T\n## A\nfirst\n### Detail\nsecond\n")
    assert len(result) == 1
    assert "### Detail" in result[0].text and "second" in result[0].text


def test_text_before_first_section_becomes_overview() -> None:
    result = split_markdown("doc.md", "# T\nIntro text.\n## A\nx\n")
    assert [chunk.heading for chunk in result] == ["Overview", "A"]
    assert result[0].chunk_id == "doc#overview"


def test_missing_title_raises() -> None:
    with pytest.raises(ValueError, match="missing '# ' title"):
        split_markdown("doc.md", "Just text, no headings.\n")


def test_section_before_title_raises() -> None:
    with pytest.raises(ValueError, match="before the '# ' title"):
        split_markdown("doc.md", "## A\nx\n# T\n")


def test_two_titles_raise() -> None:
    with pytest.raises(ValueError, match="more than one"):
        split_markdown("doc.md", "# T\n## A\nx\n# Other\n")


def test_duplicate_heading_raises() -> None:
    with pytest.raises(ValueError, match="duplicate chunk ID"):
        split_markdown("doc.md", "# T\n## Same\nx\n## Same\ny\n")


def test_heading_without_letters_raises() -> None:
    with pytest.raises(ValueError, match="no letters or digits"):
        split_markdown("doc.md", "# T\n## ???\nx\n")


# --- Missing documents ------------------------------------------------------

def test_missing_folder_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Policy folder not found"):
        load_chunks(tmp_path / "does_not_exist")


def test_folder_without_markdown_raises(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("not markdown", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="No policy documents"):
        load_chunks(tmp_path)


def test_files_are_loaded_in_name_order(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("# B\n## One\nx\n", encoding="utf-8")
    (tmp_path / "a.md").write_text("# A\n## One\nx\n", encoding="utf-8")
    assert [chunk.chunk_id for chunk in load_chunks(tmp_path)] == ["a#one", "b#one"]


# --- Documents agree with the code ------------------------------------------

def test_returns_doc_day_limits_match_eligibility(chunks: list[Chunk]) -> None:
    returns_text = "\n".join(c.text for c in chunks if c.source == "returns.md")
    assert days_mentioned(returns_text) == {STANDARD_RETURN_DAYS, ELECTRONICS_RETURN_DAYS}

    windows = chunk_by_id(chunks, "returns#return-windows").text
    assert f"Most items can be returned within {STANDARD_RETURN_DAYS} days" in windows
    assert f"Electronics can be returned within {ELECTRONICS_RETURN_DAYS} days" in windows


def test_products_doc_day_limits_match_eligibility(chunks: list[Chunk]) -> None:
    for chunk in chunks:
        if chunk.source == "products.md" and chunk.heading in CATEGORY_HEADINGS:
            expected = (
                ELECTRONICS_RETURN_DAYS if chunk.heading == "Electronics" else STANDARD_RETURN_DAYS
            )
            assert days_mentioned(chunk.text) == {expected}, chunk.chunk_id


def test_products_doc_matches_seed_products(chunks: list[Chunk]) -> None:
    seed_products = {
        (item.product_name, item.category)
        for order in build_orders(date(2026, 12, 25))
        for item in order.items
    }
    doc_products: set[tuple[str, str]] = set()
    for chunk in chunks:
        if chunk.source == "products.md" and chunk.heading in CATEGORY_HEADINGS:
            for line in chunk.text.splitlines():
                if line.startswith("- "):
                    doc_products.add((line[2:].strip(), chunk.heading.lower()))
    assert doc_products == seed_products


def test_products_doc_final_sale_items_match_seed(chunks: list[Chunk]) -> None:
    final_sale_names = {
        item.product_name
        for order in build_orders(date(2026, 12, 25))
        for item in order.items
        if item.is_final_sale
    }
    text = chunk_by_id(chunks, "products#final-sale-items").text
    for name in final_sale_names:
        assert name in text
