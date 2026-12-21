"""Task 1: cut articles into chunks (the bot's "index cards").

Level 1: chunk_fixed_size      -> the naive way (every N characters)
Level 2: split_into_sections   -> cut at headings, ignoring '#' inside code blocks,
                                  dropping noise sections like "Practice Problems"
Level 3: merge_small_sections, split_large_section -> keep chunk sizes sensible
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

# Sections that are just link lists / noise and should not become chunks
NOISE_HEADINGS = ("practice problems", "problems", "other sources", "references", "related articles")


@dataclass
class Chunk:
    id: str          # unique and stable, e.g. "graph/dijkstra.md#2"
    doc: str         # which article, e.g. "graph/dijkstra.md"
    title: str       # article title, e.g. "Dijkstra Algorithm"
    section: str     # heading path inside the article, e.g. "Algorithm > Implementation"
    text: str        # the chunk's content
    metadata: dict = field(default_factory=dict)

    def index_text(self) -> str:
        """What we actually search over: title + section + text.
        Adding the title helps a chunk like "Implementation" be found for "dijkstra code"."""
        return f"{self.title} > {self.section}\n{self.text}" if self.section else f"{self.title}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------
# Helpers (given)
# ----------------------------------------------------------------------------
def strip_front_matter(markdown: str) -> str:
    """Remove the YAML block between '---' lines at the top of a file, if present."""
    if markdown.startswith("---"):
        end = markdown.find("\n---", 3)
        if end != -1:
            return markdown[end + 4:].lstrip("\n")
    return markdown


def get_title(markdown: str, default: str) -> str:
    """Return the text of the first '# ' heading, or `default`."""
    in_code = False
    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("# "):
            return line[2:].strip()
    return default


def is_noise_heading(heading: str) -> bool:
    return heading.strip().lower() in NOISE_HEADINGS


# ----------------------------------------------------------------------------
# Level 1
# ----------------------------------------------------------------------------
def chunk_fixed_size(text: str, size: int = 1000, overlap: int = 100) -> list[str]:
    """Split text into fixed-size chunks with overlap."""
    if size <= 0:
        raise ValueError("size must be greater than 0")

    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be non-negative and smaller than size")

    if not text:
        return []

    chunks = []
    step = size - overlap

    for start in range(0, len(text), step):
        piece = text[start:start + size]

        if not piece:
            break

        chunks.append(piece)

        if start + size >= len(text):
            break

    return chunks
# ----------------------------------------------------------------------------
# Level 2
# ----------------------------------------------------------------------------
def split_into_sections(markdown: str) -> list[tuple[str, str]]:
    """Split Markdown into sections using ## and ### headings."""
    sections = []
    current_path = "Introduction"
    current_lines = []
    current_skip = False
    current_h2 = ""
    current_h2_is_noise = False
    in_code = False
    fence = None

    def save_section():
        body = "\n".join(current_lines).strip()
        if body and not current_skip:
            sections.append((current_path, body))

    for line in markdown.splitlines():
        stripped = line.strip()

        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]

            if not in_code:
                in_code = True
                fence = marker
            elif marker == fence:
                in_code = False
                fence = None

            if not current_skip:
                current_lines.append(line)
            continue

        if not in_code:
            if line.startswith("# "):
                continue

            if line.startswith("## "):
                save_section()
                current_h2 = line[3:].strip()
                current_h2_is_noise = is_noise_heading(current_h2)
                current_path = current_h2
                current_lines = []
                current_skip = current_h2_is_noise
                continue

            if line.startswith("### "):
                save_section()
                heading = line[4:].strip()
                current_path = (
                    f"{current_h2} > {heading}" if current_h2 else heading
                )
                current_lines = []
                current_skip = (
                    current_h2_is_noise or is_noise_heading(heading)
                )
                continue

        if not current_skip:
            current_lines.append(line)

    save_section()
    return sections
def merge_small_sections(
    sections: list[tuple[str, str]], min_chars: int = 300
) -> list[tuple[str, str]]:
    """Merge small sections with adjacent sections."""
    if not sections:
        return []

    merged = []
    i = 0

    while i < len(sections):
        title, body = sections[i]

        if len(body.strip()) < min_chars:

            # Merge the first small section with the next section.
            if not merged and i + 1 < len(sections):
                next_title, next_body = sections[i + 1]
                merged.append((
                    title + " + " + next_title,
                    body.strip() + "\n\n" + next_body.strip()
                ))
                i += 2
                continue

            # Merge other small sections into the previous section.
            elif merged:
                prev_title, prev_body = merged[-1]
                merged[-1] = (
                    prev_title + " + " + title,
                    prev_body + "\n\n" + body.strip()
                )
                i += 1
                continue

        merged.append((title, body))
        i += 1

    return merged
def _blocks(body: str) -> list[str]:
    """Paragraphs separated by blank lines, but a ``` code block is always kept in one piece."""
    blocks, current, in_code = [], [], False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        if not in_code and line.strip() == "" and current:
            blocks.append("\n".join(current))
            current = []
        elif not (line.strip() == "" and not current):
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def split_large_section(
    body: str, max_chars: int = 2500
) -> list[str]:
    """Split a section between paragraphs without breaking code blocks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than 0")

    blocks = _blocks(body)
    chunks = []
    current = ""

    for block in blocks:
        if not current:
            current = block
            continue

        candidate = current + "\n\n" + block

        if len(candidate) > max_chars:
            chunks.append(current)
            current = block
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks
def chunk_article(markdown: str, doc: str, min_chars: int = 300, max_chars: int = 2500,
                  use_size_rules: bool = True) -> list[Chunk]:
    """Turn one markdown article into a list of Chunks."""
    markdown = strip_front_matter(markdown)
    title = get_title(markdown, default=doc)
    sections = split_into_sections(markdown)
    if use_size_rules:
        try:
            sections = merge_small_sections(sections, min_chars)
            sized = []
            for path, body in sections:
                parts = split_large_section(body, max_chars)
                for i, part in enumerate(parts):
                    sized.append((path if len(parts) == 1 else f"{path} (part {i + 1})", part))
            sections = sized
        except NotImplementedError:
            pass  # Level 3 not done yet: fine, just use the plain sections
    topic = doc.split("/")[0] if "/" in doc else "misc"
    return [
        Chunk(id=f"{doc}#{i}", doc=doc, title=title, section=path, text=body,
              metadata={"topic": topic, "chars": len(body)})
        for i, (path, body) in enumerate(sections)
    ]


def chunk_article_fixed(markdown: str, doc: str, size: int = 1000, overlap: int = 100) -> list[Chunk]:
    """The Level 1 baseline, packaged as Chunks so we can compare it in Task 4."""
    markdown = strip_front_matter(markdown)
    title = get_title(markdown, default=doc)
    topic = doc.split("/")[0] if "/" in doc else "misc"
    return [
        Chunk(id=f"{doc}#f{i}", doc=doc, title=title, section="", text=piece,
              metadata={"topic": topic, "chars": len(piece)})
        for i, piece in enumerate(chunk_fixed_size(markdown, size, overlap))
    ]
