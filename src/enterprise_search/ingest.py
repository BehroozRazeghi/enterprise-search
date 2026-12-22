# SPDX-License-Identifier: Apache-2.0
"""Loaders that turn files and exported records into :class:`Document` objects.

Supported inputs
    * plain text, Markdown, reStructuredText, log files
    * HTML (tags, scripts and styles removed)
    * PDF and DOCX (optional extras; uses the Document Intelligence parser when it is installed)
    * JSON / JSONL records with configurable title and text fields
    * EnterpriseRAG-Bench documents (labelled JSON under ``generated_data/sources``)
"""
from __future__ import annotations

import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Iterator

from .models import Document

TEXT_SUFFIXES = {'.txt', '.md', '.markdown', '.rst', '.log', '.text'}
SKIP_DIRS = {'.git', '__pycache__', 'node_modules', '.venv', 'venv'}


class UnsupportedFile(ValueError):
    pass


def stable_id(*parts: str) -> str:
    return 'doc_' + hashlib.sha1('\x1f'.join(parts).encode('utf-8')).hexdigest()[:20]


class _HTMLText(HTMLParser):
    _SKIP = {'script', 'style', 'noscript', 'template'}
    _BLOCK = {'p', 'div', 'br', 'li', 'tr', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'section', 'article', 'table', 'ul', 'ol'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ''
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
        elif tag == 'title':
            self._in_title = True
        elif tag in self._BLOCK:
            self.parts.append('\n')
        if tag in ('h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
            self.parts.append('#' * int(tag[1]) + ' ')

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1
        elif tag == 'title':
            self._in_title = False
        elif tag in self._BLOCK:
            self.parts.append('\n')

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    parser = _HTMLText()
    parser.feed(html)
    lines = [' '.join(line.split()) for line in ''.join(parser.parts).splitlines()]
    text, blank = [], False
    for line in lines:
        if line:
            text.append(line)
            blank = False
        elif not blank and text:
            text.append('')
            blank = True
    return parser.title.strip(), '\n'.join(text).strip()


def _pdf_text(path: Path) -> str:
    try:  # Project 01 of this portfolio: layout-aware parsing with OCR fallback
        from document_intelligence.structured import load_pages
        return '\n\n'.join(page.text for page in load_pages(path))
    except ImportError:
        pass
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise UnsupportedFile("PDF support needs: pip install 'enterprise-search[files]'") from exc
    return '\n\n'.join((page.extract_text() or '') for page in PdfReader(str(path)).pages)


def _docx_text(path: Path) -> str:
    try:
        import docx
    except ImportError as exc:
        raise UnsupportedFile("DOCX support needs: pip install 'enterprise-search[files]'") from exc
    document = docx.Document(str(path))
    lines = []
    for p in document.paragraphs:
        style = (p.style.name or '').lower() if p.style is not None else ''
        prefix = '#' * int(style[-1]) + ' ' if style.startswith('heading') and style[-1].isdigit() else ''
        lines.append(prefix + p.text)
    for table in document.tables:
        for row in table.rows:
            lines.append(' | '.join(cell.text.strip() for cell in row.cells))
    return '\n'.join(lines)


def _first_line(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip().lstrip('#').strip()
        if line:
            return line[:200]
    return fallback


def load_file(path: Path, root: Path | None = None, source: str | None = None) -> Document:
    """Load one file. ``source`` defaults to the first folder below ``root``."""
    path = Path(path)
    root = Path(root) if root else path.parent
    rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
    suffix = path.suffix.lower()
    title = ''
    if suffix in TEXT_SUFFIXES:
        text = path.read_text(encoding='utf-8', errors='replace')
    elif suffix in ('.html', '.htm'):
        title, text = html_to_text(path.read_text(encoding='utf-8', errors='replace'))
    elif suffix == '.pdf':
        text = _pdf_text(path)
    elif suffix == '.docx':
        text = _docx_text(path)
    else:
        raise UnsupportedFile(f'Unsupported file type: {path.name}')
    parts = rel.split('/')
    return Document(id=stable_id(rel), text=text.strip(), title=title or _first_line(text, path.stem),
                    source=source or (parts[0] if len(parts) > 1 else 'files'), uri=rel)


def record_to_document(record: dict, *, title_field: str = 'title', text_fields: Iterable[str] = ('text',),
                       id_field: str = 'id', source: str = 'records', uri: str = '') -> Document:
    """Map one JSON record to a document. Remaining scalar fields are kept as metadata."""
    text_fields = list(text_fields)
    missing = [f for f in text_fields if f not in record]
    if missing:
        raise ValueError(f'Record has no field {missing[0]!r}')
    parts = []
    for name in text_fields:
        value = record[name]
        value = '\n'.join(str(v) for v in value) if isinstance(value, list) else str(value)
        parts.append(value if len(text_fields) == 1 else f'{name}:\n{value}')
    text = '\n\n'.join(parts)
    title = str(record.get(title_field, '')) or _first_line(text, '')
    skip = set(text_fields) | {title_field, id_field, 'acl'}
    metadata = {k: v for k, v in record.items() if k not in skip and isinstance(v, (str, int, float, bool))}
    acl = record.get('acl') or ()
    doc_id = str(record[id_field]) if record.get(id_field) not in (None, '') else stable_id(uri, title, text[:200])
    return Document(id=doc_id, text=text, title=title, source=str(record.get('source', source)), uri=uri,
                    metadata=metadata, acl=tuple(str(a) for a in acl))


def load_records(path: Path, **mapping) -> Iterator[Document]:
    """Read a ``.jsonl`` file (one record per line) or a ``.json`` file (one record or a list)."""
    path = Path(path)
    if path.suffix.lower() == '.jsonl':
        with path.open(encoding='utf-8') as handle:
            for n, line in enumerate(handle):
                if line.strip():
                    yield record_to_document(json.loads(line), uri=f'{path.name}#{n + 1}', **mapping)
        return
    data = json.loads(path.read_text(encoding='utf-8'))
    for n, record in enumerate(data if isinstance(data, list) else [data]):
        yield record_to_document(record, uri=f'{path.name}#{n + 1}', **mapping)


def load_folder(root: Path, *, source: str | None = None, on_error=None) -> Iterator[Document]:
    """Walk a folder. Unsupported or unreadable files are reported through ``on_error`` and skipped."""
    root = Path(root)
    for path in sorted(root.rglob('*')):
        if not path.is_file() or any(part in SKIP_DIRS or part.startswith('.') for part in path.relative_to(root).parts):
            continue
        suffix = path.suffix.lower()
        try:
            if suffix in ('.jsonl', '.json'):
                yield from load_records(path, source=source or 'records')
            else:
                doc = load_file(path, root, source)
                if doc.text:
                    yield doc
        except (UnsupportedFile, ValueError, OSError, KeyError) as exc:
            if on_error:
                on_error(path, exc)


# --- EnterpriseRAG-Bench -------------------------------------------------------------------------

ERB_METADATA = ('author', 'owner', 'owner_team', 'team', 'status', 'created_at', 'updated_at', 'last_updated',
                'last_modified', 'channel', 'space', 'project', 'repo', 'priority', 'confidentiality',
                'mailbox_owner', 'customer_company', 'recorded_at', 'doc_type')


def unescape_newlines(text: str) -> str:
    """Some generated documents carry the two characters ``\\n`` instead of line breaks. Left alone they
    glue words together for the tokenizer ("\\nGoal" -> "ngoal") and hide all paragraph structure."""
    literal = text.count('\\n')
    if literal >= 2 and literal > text.count('\n'):
        text = text.replace('\\n', '\n').replace('\\t', '\t')
    return text


def erb_document(data: dict, rel_path: str) -> Document:
    """One benchmark document. Title and content follow the benchmark's own field labels, so the text
    equals what its export script writes to ``.txt``."""
    title = str(data[data['title_field_name']])
    names = data['content_field_names']
    if len(names) == 1:
        value = data[names[0]]
        content = '\n'.join(str(v) for v in value) if isinstance(value, list) else str(value)
    else:
        blocks = []
        for name in names:
            value = data[name]
            value = '\n'.join(str(v) for v in value) if isinstance(value, list) else value
            blocks.append(f'{name}:\n{value}')
        content = '\n\n'.join(blocks)
    metadata = {k: data[k] for k in ERB_METADATA if isinstance(data.get(k), (str, int, float))}
    content = unescape_newlines(content)
    return Document(id=data['dataset_doc_uuid'], text=content, title=title, source=rel_path.split('/', 1)[0],
                    uri=rel_path, metadata=metadata)


def load_erb(sources_dir: Path, only_ids: set[str] | None = None, on_error=None) -> Iterator[Document]:
    """Iterate ``EnterpriseRAG-Bench/generated_data/sources``. ``only_ids`` needs ``../uuid_index.json``."""
    sources_dir = Path(sources_dir)
    if only_ids is not None:
        index = json.loads((sources_dir.parent / 'uuid_index.json').read_text())
        paths = sorted(sources_dir / index[i] for i in only_ids if i in index)
    else:
        paths = sorted(sources_dir.rglob('*.json'))
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            yield erb_document(data, path.relative_to(sources_dir).as_posix())
        except (KeyError, ValueError, OSError, TypeError) as exc:
            if on_error:
                on_error(path, exc)


def looks_like_erb(root: Path) -> bool:
    root = Path(root)
    return (root.parent / 'uuid_index.json').exists() and (root / 'slack').is_dir()


def load_any(path: Path, on_error=None) -> Iterator[Document]:
    path = Path(path)
    if path.is_dir():
        yield from (load_erb(path, on_error=on_error) if looks_like_erb(path) else load_folder(path, on_error=on_error))
    elif path.suffix.lower() in ('.json', '.jsonl'):
        yield from load_records(path)
    else:
        yield load_file(path)
