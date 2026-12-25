"""Split the policy documents into chunks, one chunk per `##` section.

Document format (data/policies/*.md):
    # Document title          <- required, exactly one, first heading in the file
    ## Section heading         <- each one starts a new chunk
    section text ...           <- `###` lines and everything else stay in the section

Run from the project root to print every chunk:
    python -m app.rag.chunking
"""

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_POLICIES_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "policies"

# Heading for text between the title and the first `##` heading, if there is any.
OVERVIEW_HEADING: str = "Overview"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # stable: "<file stem>#<heading slug>", e.g. "returns#return-windows"
    source: str    # file name, e.g. "returns.md"
    title: str     # document title from the `#` line
    heading: str   # section heading from the `##` line
    text: str      # "<title> > <heading>" header, a blank line, then the section body


def slugify(heading: str) -> str:
    """Turn a heading into a lowercase ID part: "Final-sale items" -> "final-sale-items"."""
    slug = re.sub(r"[^a-z0-9]+", "-", heading.lower())
    return slug.strip("-")


def make_chunk(source: str, title: str, heading: str, body_lines: list[str]) -> Chunk | None:
    """Build one chunk, or return None if the section has no text."""
    body = "\n".join(body_lines).strip()
    if not body:
        return None
    chunk_id = f"{Path(source).stem}#{slugify(heading)}"
    text = f"{title} > {heading}\n\n{body}"
    return Chunk(chunk_id, source, title, heading, text)


def split_markdown(source: str, markdown: str) -> list[Chunk]:
    """Split one Markdown document into chunks, one per `##` section.

    Pure function: no files are read, so tests can pass a string.
    Raises ValueError if the title is missing or two sections give the same chunk ID.
    """
    title: str | None = None
    heading: str = OVERVIEW_HEADING
    body_lines: list[str] = []
    chunks: list[Chunk] = []

    for line in markdown.splitlines():
        if line.startswith("# "):
            if title is not None:
                raise ValueError(f"{source}: more than one '# ' title line")
            title = line[2:].strip()
        elif line.startswith("## "):
            if title is None:
                raise ValueError(f"{source}: a '## ' heading appears before the '# ' title")
            chunk = make_chunk(source, title, heading, body_lines)
            if chunk is not None:
                chunks.append(chunk)
            heading = line[3:].strip()
            if not slugify(heading):
                raise ValueError(f"{source}: '## ' heading has no letters or digits: {line!r}")
            body_lines = []
        else:
            body_lines.append(line)

    if title is None:
        raise ValueError(f"{source}: missing '# ' title line")

    last_chunk = make_chunk(source, title, heading, body_lines)
    if last_chunk is not None:
        chunks.append(last_chunk)

    seen_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen_ids:
            raise ValueError(f"{source}: duplicate chunk ID {chunk.chunk_id!r} (repeated heading?)")
        seen_ids.add(chunk.chunk_id)

    return chunks


def load_chunks(policies_dir: Path = DEFAULT_POLICIES_DIR) -> list[Chunk]:
    """Read every *.md file in policies_dir (sorted by name) and return all chunks.

    Raises FileNotFoundError if the folder is missing or has no Markdown files.
    """
    if not policies_dir.is_dir():
        raise FileNotFoundError(f"Policy folder not found: {policies_dir}")

    paths = sorted(policies_dir.glob("*.md"))  # sorted: glob order differs between systems
    if not paths:
        raise FileNotFoundError(f"No policy documents (*.md) found in {policies_dir}")

    chunks: list[Chunk] = []
    for path in paths:
        markdown = path.read_text(encoding="utf-8")  # explicit: Windows may default to cp1252
        chunks.extend(split_markdown(path.name, markdown))
    return chunks


def main() -> None:
    chunks = load_chunks()
    for chunk in chunks:
        word_count = len(chunk.text.split())
        print(f"=== {chunk.chunk_id}  (source={chunk.source}, words={word_count})")
        print(chunk.text)
        print()
    print(f"Total chunks: {len(chunks)}")


if __name__ == "__main__":
    main()
