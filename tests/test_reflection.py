import json

from secondbrain.memory.reflection import reflect_session


class FakeMemory:
    def __init__(self):
        self.items = [{"id": "m1", "memory": "User works from home 2 days a week", "score": 0.9}]
        self.saved = []

    def search_memory(self, user_id, query, limit=5):
        return {"results": list(self.items)}

    def save_memory(self, user_id, messages, metadata=None, infer=True):
        self.saved.append(messages[0]["content"])
        self.metadata = metadata
        return {"results": [{"id": "m2", "memory": messages[0]["content"]}]}


    def refresh_memory(self, memory_id):
        self.refreshed = memory_id

    def deprecate_memory(self, memory_id, superseded_by):
        self.deprecated = (memory_id, superseded_by)


class FakeStore:
    def __init__(self):
        self.dead = {}

    def deprecated_ids(self, user_id):
        return set(self.dead)

    def deprecate(self, memory_id, user_id, old_text, superseded_by, new_text, reason):
        self.dead[memory_id] = (superseded_by, new_text)


def fake_llm(prompt: str) -> str:
    if "Existing memories" in prompt:
        return json.dumps({"1": "CONTRADICTS"})
    return json.dumps(["User now works from home 3 days a week"])


def test_tc09_contradiction_deprecates_old_and_adds_new():
    mem, store = FakeMemory(), FakeStore()
    stats = reflect_session("u1", [{"role": "user", "content": "I work from home 3 days now"}],
                            memory=mem, store=store, llm_call=fake_llm)
    assert stats == {"facts": 1, "added": 1, "skipped_same": 0, "deprecated": 1}
    assert "m1" in store.dead and store.dead["m1"][0] == "m2"
    assert mem.saved == ["User now works from home 3 days a week"]
    assert mem.metadata["supersedes"] == ["m1"] and mem.metadata["status"] == "active"
    assert mem.deprecated == ("m1", "m2")


def test_similarity_below_tau_is_not_judged():
    mem, store = FakeMemory(), FakeStore()
    mem.items[0]["score"] = 0.79

    def llm(prompt):
        assert "Existing memories" not in prompt
        return json.dumps(["User likes tea"])

    stats = reflect_session("u1", [{"role": "user", "content": "x"}], memory=mem, store=store, llm_call=llm)
    assert stats["added"] == 1 and not store.dead


def test_reflection_is_queued_when_a_worker_runs(monkeypatch):
    from secondbrain.memory.reflection import schedule_reflection
    from secondbrain.queues import client, jobs

    class Job:
        id = "j1"

    seen = []
    monkeypatch.setattr(client, "worker_available", lambda: True)
    monkeypatch.setattr(client.queue, "enqueue", lambda fn, *a, **kw: seen.append(fn) or seen.append(kw["description"]) or Job())
    assert schedule_reflection("u1", [{"role": "user", "content": "x"}]) == {"status": "queued", "job_id": "j1"}
    assert seen == [jobs.reflect_session_job, "memory review"]  # no chat text in the worker log


def test_same_fact_is_not_duplicated():
    mem, store = FakeMemory(), FakeStore()

    def llm(prompt):
        return json.dumps({"1": "SAME"}) if "Existing memories" in prompt else json.dumps(["User works from home 2 days a week"])

    stats = reflect_session("u1", [{"role": "user", "content": "x"}], memory=mem, store=store, llm_call=llm)
    assert stats["skipped_same"] == 1 and stats["added"] == 0 and not store.dead
    assert mem.refreshed == "m1"  # only the timestamp changes


def test_age_decay_baseline(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace as NS

    from secondbrain.memory.long_term import LongTermMemory
    from secondbrain.rag.embeddings import gemini_embeddings

    old = (datetime.now(timezone.utc) - timedelta(days=100)).isoformat()
    new = datetime.now(timezone.utc).isoformat()
    hits = [NS(id="old", score=0.9, payload={"data": "2 days", "created_at": old}),
            NS(id="new", score=0.8, payload={"data": "3 days", "created_at": new})]
    ltm = LongTermMemory.__new__(LongTermMemory)
    ltm.memory = NS(vector_store=NS(search=lambda **kw: hits))
    monkeypatch.setattr(gemini_embeddings, "get_embedding_model", lambda: NS(embed_query=lambda q: [1.0]))
    assert [m["id"] for m in ltm.search_memory("u", "q")["results"]] == ["old", "new"]
    monkeypatch.setenv("MEMORY_DECAY", "0.01")
    assert [m["id"] for m in ltm.search_memory("u", "q")["results"]] == ["new", "old"]


def test_bad_llm_output_is_safe():
    mem, store = FakeMemory(), FakeStore()
    stats = reflect_session("u1", [{"role": "user", "content": "x"}], memory=mem, store=store,
                            llm_call=lambda p: "not json")
    assert stats["facts"] == 0 and stats["added"] == 0
