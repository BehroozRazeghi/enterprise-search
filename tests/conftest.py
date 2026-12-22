import json
from pathlib import Path

import pytest

from enterprise_search.chunking import ChunkConfig
from enterprise_search.index import build_index
from enterprise_search.ingest import load_any
from enterprise_search.llm import Usage

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / 'examples' / 'corpus'


@pytest.fixture(scope='session')
def example_docs():
    return list(load_any(CORPUS))


@pytest.fixture()
def index(tmp_path, example_docs):
    ix = build_index(tmp_path / 'idx', example_docs, chunking=ChunkConfig('section', 80), embedder='hash')
    yield ix
    ix.close()


class FakeLLM:
    """Returns queued structured replies and records the prompts it was given."""
    provider, model = 'fake', 'fake-1'

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def structured(self, system, user, schema):
        self.calls.append((system, user, schema))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            reply = reply(system, user)
        return json.loads(json.dumps(reply)), Usage(100, 20)


@pytest.fixture()
def fake_llm():
    return FakeLLM
