"""An LLM-suggested first batch (BAIGLE #67).

The LLM labels a random sample of the pool, then the first batch is picked so
that each suggested label is in it, rarest first. Without it a random first
batch can miss a rare label entirely. The holdout is drawn before, so no
suggestion ever touches it.
"""
import json

import pytest
from cryptography.fernet import Fernet

from legal_ml_core import AnnotationTask, LLMSuggestion, db
from legal_ml_core.llm import access, client as llm_client
from legal_ml_core.llm.suggest import (
    SEED_DESTINATION_CHANGED,
    SEED_NOT_CONFIRMED,
    process_llm_annotation_task,
)
from legal_ml_core.models import LLMAcknowledgement
from legal_ml_core.routes import llm as llm_routes
from tests.active_learning_helpers import label_next, link_dataset, start, state
from tests.conftest import TEST_USER_ID

DESTINATION = "llm.test"
LABELS = ["obligation", "permission"]
# 54 obligations and 6 permissions: a random batch of 6 often has no permission.
TEXTS = [f"the tenant shall pay rent {i}" for i in range(54)] + [f"the tenant may sublet {i}" for i in range(6)]


class FakeProvider:
    """Stands in for ``requests.post``: 'may', or a text in ``permissions``,
    reads as a permission."""

    def __init__(self):
        self.calls = []
        self.fail = False
        self.permissions = set()

    def __call__(self, url, json=None, headers=None, **kwargs):
        self.calls.append(json)
        self._text = json["messages"][-1]["content"]
        return self

    @property
    def status_code(self):
        return 500 if self.fail else 200

    def json(self):
        rare = " may " in self._text or any(text in self._text for text in self.permissions)
        label = "permission" if rare else "obligation"
        content = json.dumps({"label": label, "rationale": "the verb"})
        return {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 50}}


@pytest.fixture
def provider(monkeypatch):
    fake = FakeProvider()
    monkeypatch.setattr(llm_client.requests, "post", fake)
    return fake


@pytest.fixture
def headers(app):
    app.config.update(
        LLM_ENCRYPTION_KEY=Fernet.generate_key().decode(),
        LLM_SHARED_ENDPOINT={
            "base_url": "https://llm.test/v1",
            "api_key": "shared-key",
            "model": "shared-model",
            "destination": DESTINATION,
        },
        FEATURE_GATE=lambda feature, claims: feature == "llm.shared_key",
    )
    claims = {"sub": TEST_USER_ID, "email": "a@um.test", "email_verified": True}
    return {"Authorization": f"Bearer test-token::{json.dumps(claims)}"}


@pytest.fixture
def dataset_id(app, tmp_path):
    return link_dataset(app, tmp_path, TEXTS, dataset_labels=LABELS)


def _ack(client, headers, dataset_id):
    # Like the panel, confirm the destination /status shows.
    destination = client.get("/api/llm/status", headers=headers).get_json()["destination"]
    resp = client.post(
        f"/api/llm/datasets/{dataset_id}/acknowledgement", json={"destination": destination}, headers=headers
    )
    assert resp.status_code == 200, resp.get_json()


def _start_llm_seed(client, headers, dataset_id, **options):
    return start(
        client, headers, dataset_id, seed_source="llm", batch_size=6, holdout_percent=10, confirm_estimate=True, **options
    )


def _queued(fake_redis):
    return [json.loads(raw) for raw in fake_redis.lrange("llm_queue", 0, -1)]


def test_the_llm_seed_is_offered(client, headers):
    resp = client.get("/api/active-learning/settings", headers=headers)

    assert resp.get_json()["seed_sources"] == {"random": True, "llm": True}


def test_starting_with_an_llm_seed_queues_one_job_on_a_pool_sample(client, headers, dataset_id, fake_redis):
    _ack(client, headers, dataset_id)

    resp = _start_llm_seed(client, headers, dataset_id)

    assert resp.status_code == 201, resp.get_json()
    assert resp.get_json()["seed"]["status"] == "queued"
    [job] = _queued(fake_redis)
    assert job["dataset_id"] == dataset_id and job["owner_id"] == TEST_USER_ID
    # Three times the batch, and none of it from the holdout.
    assert len(job["task_ids"]) == 18
    holdout = {task.id for task in AnnotationTask.query.filter_by(dataset_id=dataset_id, is_holdout=True)}
    assert holdout and not holdout & set(job["task_ids"])


def test_an_llm_seed_queues_uuid_ids_as_strings(client, headers, dataset_id, fake_redis, ids_load_as_uuids):
    _ack(client, headers, dataset_id)

    resp = _start_llm_seed(client, headers, dataset_id)

    assert resp.status_code == 201, resp.get_json()
    assert ids_load_as_uuids, "the seed never sized its job through _estimate"
    [job] = _queued(fake_redis)
    assert job["dataset_id"] == dataset_id
    pool = {task.id for task in AnnotationTask.query.filter_by(dataset_id=dataset_id)}
    assert len(job["task_ids"]) == 18 and set(job["task_ids"]) <= pool


def test_an_llm_seed_needs_the_reviewed_estimate(client, headers, dataset_id, fake_redis):
    _ack(client, headers, dataset_id)

    resp = start(client, headers, dataset_id, seed_source="llm", batch_size=6)

    assert resp.status_code == 400
    assert state(client, headers, dataset_id)["active"] is False
    assert _queued(fake_redis) == []


def test_an_llm_seed_needs_the_acknowledgement(client, headers, dataset_id, fake_redis):
    resp = _start_llm_seed(client, headers, dataset_id)

    assert resp.status_code == 409
    assert resp.get_json()["code"] == "acknowledgement_required"
    assert state(client, headers, dataset_id)["active"] is False
    assert _queued(fake_redis) == []


def test_an_llm_seed_waits_for_the_owners_running_job(client, headers, dataset_id, fake_redis):
    from legal_ml_core.queue_contract import llm_active_job_key, llm_job_status_key

    fake_redis.set(llm_active_job_key(TEST_USER_ID), "busy")
    fake_redis.set(llm_job_status_key("busy"), json.dumps({"status": "running"}))
    _ack(client, headers, dataset_id)

    resp = _start_llm_seed(client, headers, dataset_id)

    assert resp.status_code == 409
    body = resp.get_json()
    assert (body["success"], body["code"], body["job_id"]) == (False, "job_running", "busy")
    assert state(client, headers, dataset_id)["active"] is False
    assert _queued(fake_redis) == []
    assert fake_redis.keys("llm_job_status_*") == [llm_job_status_key("busy")]


def test_an_llm_seed_becomes_the_owners_active_job_until_it_ends(
    client, headers, dataset_id, fake_redis, provider
):
    from legal_ml_core.queue_contract import llm_active_job_key

    _ack(client, headers, dataset_id)
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    [job] = _queued(fake_redis)
    assert fake_redis.get(llm_active_job_key(TEST_USER_ID)) == job["job_id"]
    _run_seed_job(fake_redis)
    assert fake_redis.get(llm_active_job_key(TEST_USER_ID)) is None


def test_a_failed_commit_frees_the_claimed_seed(client, headers, dataset_id, fake_redis, monkeypatch):
    from legal_ml_core.queue_contract import llm_active_job_key

    _ack(client, headers, dataset_id)

    def boom():
        raise RuntimeError("db down")

    monkeypatch.setattr(db.session, "commit", boom)
    with pytest.raises(RuntimeError):
        _start_llm_seed(client, headers, dataset_id)
    assert fake_redis.get(llm_active_job_key(TEST_USER_ID)) is None
    assert fake_redis.keys("llm_job_status_*") == []


def _run_seed_job(fake_redis):
    [raw] = fake_redis.lrange("llm_queue", 0, -1)
    fake_redis.delete("llm_queue")
    process_llm_annotation_task(json.loads(raw), fake_redis)


def _first_batch(client, headers, dataset_id, rare):
    """The next six items the queue serves, labelled as a user would."""
    return label_next(client, headers, dataset_id, lambda text: "permission" if text in rare else "obligation", 6)


def test_the_first_batch_has_every_suggested_label_with_its_suggestion(
    client, headers, app, tmp_path, fake_redis, provider
):
    dataset_id = link_dataset(app, tmp_path, [f"the tenant shall pay rent {i}." for i in range(60)], dataset_labels=LABELS)
    _ack(client, headers, dataset_id)
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    # The LLM finds the rare label only in the two sampled items the random
    # order would serve last, so a random first batch never has it.
    [job] = _queued(fake_redis)
    sample = AnnotationTask.query.filter(AnnotationTask.id.in_(job["task_ids"])).order_by(AnnotationTask.score)
    rare = [task.text for task in sample.limit(2)]
    provider.permissions = set(rare)

    _run_seed_job(fake_redis)

    assert state(client, headers, dataset_id)["seed"]["status"] == "completed"
    batch = _first_batch(client, headers, dataset_id, rare)
    assert set(rare) <= {task["text"] for task in batch}
    suggested = {s.task_id for s in LLMSuggestion.query}
    assert all(task["id"] in suggested for task in batch)


def test_a_seed_over_the_monthly_limit_starts_nothing(client, app, headers, dataset_id, fake_redis):
    app.config["LLM_MONTHLY_TOKEN_CAP"] = 10
    _ack(client, headers, dataset_id)

    resp = _start_llm_seed(client, headers, dataset_id)

    assert resp.status_code == 429
    assert resp.get_json()["code"] == "budget_exhausted"
    assert resp.get_json()["byok_available"] is True
    assert state(client, headers, dataset_id)["active"] is False
    assert _queued(fake_redis) == []


def test_a_failed_seed_leaves_the_random_order_to_label(client, headers, dataset_id, fake_redis, provider):
    _ack(client, headers, dataset_id)
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    provider.fail = True

    _run_seed_job(fake_redis)

    seed = state(client, headers, dataset_id)["seed"]
    assert seed["status"] == "failed" and seed["error"]
    assert len(_first_batch(client, headers, dataset_id, set())) == 6


def _estimate(client, headers, dataset_id, **options):
    return client.post(
        f"/api/active-learning/datasets/{dataset_id}/seed-estimate",
        json={"batch_size": 6, "holdout_percent": 10, **options},
        headers=headers,
    )


def test_the_seed_is_priced_before_anything_starts(client, headers, dataset_id, fake_redis):
    resp = _estimate(client, headers, dataset_id)

    assert resp.status_code == 200, resp.get_json()
    body = resp.get_json()
    assert body["tasks"] == 18
    assert body["estimated_tokens"] > 0
    assert body["destination"] == DESTINATION
    assert body["within_budget"] is True
    assert state(client, headers, dataset_id)["active"] is False
    assert AnnotationTask.query.count() == 0


def test_the_estimate_says_when_the_seed_is_over_the_limit(client, app, headers, dataset_id):
    app.config["LLM_MONTHLY_TOKEN_CAP"] = 10

    assert _estimate(client, headers, dataset_id).get_json()["within_budget"] is False


def test_a_dataset_without_named_labels_cannot_have_an_llm_seed(client, app, headers, tmp_path):
    typed = link_dataset(app, tmp_path, TEXTS)

    resp = _estimate(client, headers, typed)

    assert resp.status_code == 400
    assert "labels" in resp.get_json()["error"]


def test_an_llm_seed_on_a_free_model_never_asks_for_the_providers_allowance(
    client, app, headers, dataset_id, fake_redis, monkeypatch
):
    # The seed only needs within_budget; seed-estimate's response is unchanged.
    from legal_ml_core.routes import llm as llm_routes

    asked = []
    monkeypatch.setattr(
        llm_routes, "openrouter_free_allowance", lambda *a: asked.append(a) or (50, None)
    )
    app.config["LLM_SHARED_ENDPOINT"] = {
        **app.config["LLM_SHARED_ENDPOINT"],
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
    }
    _ack(client, headers, dataset_id)

    resp = _start_llm_seed(client, headers, dataset_id)

    assert resp.status_code == 201, resp.get_json()
    assert len(_queued(fake_redis)) == 1
    assert asked == []


def test_an_llm_seed_on_a_free_shared_model_never_reads_the_balance(
    client, app, headers, dataset_id, fake_redis
):
    class BalanceUnread:
        reads = 0

        def remaining(self, owner_id):
            BalanceUnread.reads += 1
            raise ConnectionError("down")

        def record(self, owner_id, tokens, key):
            pass

    app.config["USAGE_METER"] = BalanceUnread()
    app.config["LLM_SHARED_ENDPOINT"] = {
        **app.config["LLM_SHARED_ENDPOINT"],
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
    }
    _ack(client, headers, dataset_id)

    resp = _estimate(client, headers, dataset_id)
    assert resp.status_code == 200, resp.get_json()
    assert (resp.get_json()["remaining_tokens"], resp.get_json()["within_budget"]) == (None, True)
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    assert BalanceUnread.reads == 0


def test_a_failed_seed_enqueue_frees_the_owner(client, headers, dataset_id, fake_redis, monkeypatch):
    from legal_ml_core.queue_contract import llm_active_job_key

    _ack(client, headers, dataset_id)

    def down(*args, **kwargs):
        raise ConnectionError("redis went away")

    monkeypatch.setattr(fake_redis, "lpush", down)
    with pytest.raises(ConnectionError):
        _start_llm_seed(client, headers, dataset_id)
    assert fake_redis.get(llm_active_job_key(TEST_USER_ID)) is None
    assert fake_redis.keys("llm_job_status_*") == []
    assert fake_redis.keys("al_seed_job_*") == []


def test_a_failed_seed_enqueue_leaves_the_owner_free_to_start_again(
    client, headers, dataset_id, fake_redis, monkeypatch
):
    from legal_ml_core.queue_contract import claim_llm_job

    _ack(client, headers, dataset_id)
    monkeypatch.setattr(fake_redis, "lpush", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("down")))
    with pytest.raises(ConnectionError):
        _start_llm_seed(client, headers, dataset_id)
    assert claim_llm_job(fake_redis, TEST_USER_ID, "next", 1) is None


def test_an_llm_seed_on_a_free_model_forgets_the_kept_allowance(
    client, app, headers, dataset_id, fake_redis, monkeypatch
):
    from legal_ml_core.routes import active_learning as al_routes

    forgotten = []
    monkeypatch.setattr(al_routes, "forget_openrouter_allowance", lambda *a: forgotten.append(a))
    app.config["LLM_SHARED_ENDPOINT"] = {
        **app.config["LLM_SHARED_ENDPOINT"],
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
    }
    _ack(client, headers, dataset_id)

    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    assert forgotten == [("https://openrouter.ai/api/v1", "shared-key")]


def test_an_llm_seed_on_a_paid_model_keeps_the_allowance(
    client, headers, dataset_id, fake_redis, monkeypatch
):
    from legal_ml_core.routes import active_learning as al_routes

    forgotten = []
    monkeypatch.setattr(al_routes, "forget_openrouter_allowance", lambda *a: forgotten.append(a))
    _ack(client, headers, dataset_id)

    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    assert forgotten == []


# A queued seed sends only where its consent was given (BAIGLE #233)


def test_an_llm_seed_records_the_destination_it_checked(client, headers, dataset_id, fake_redis):
    _ack(client, headers, dataset_id)
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    [job] = _queued(fake_redis)
    assert job["destination"] == DESTINATION


def test_a_seed_whose_provider_changed_while_queued_sends_nothing(
    client, app, headers, dataset_id, fake_redis, provider
):
    _ack(client, headers, dataset_id)
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    labelled = label_next(client, headers, dataset_id, lambda text: "obligation", 1)
    app.config["LLM_SHARED_ENDPOINT"] = {
        **app.config["LLM_SHARED_ENDPOINT"],
        "base_url": "https://elsewhere.test/v1",
        "destination": "elsewhere.test",
    }

    _run_seed_job(fake_redis)

    seed = state(client, headers, dataset_id)["seed"]
    assert (seed["status"], seed["code"], seed["destination"]) == (
        "failed",
        "destination_changed",
        "elsewhere.test",
    )
    assert "elsewhere.test" in seed["error"] and "changed" in seed["error"]
    assert provider.calls == []
    assert LLMSuggestion.query.count() == 0
    # The label made before stays, and the loop goes on in the random order.
    [task] = labelled
    db.session.expire_all()
    assert db.session.get(AnnotationTask, task["id"]).annotation_label == "obligation"
    assert len(_first_batch(client, headers, dataset_id, set())) == 6


def test_a_seed_from_before_destinations_is_refused(client, headers, dataset_id, fake_redis, provider):
    # Acknowledged, but the message can't show which provider Start approved.
    _ack(client, headers, dataset_id)
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    [raw] = fake_redis.lrange("llm_queue", 0, -1)
    fake_redis.delete("llm_queue")
    message = json.loads(raw)
    del message["destination"]

    process_llm_annotation_task(message, fake_redis)

    seed = state(client, headers, dataset_id)["seed"]
    assert (seed["status"], seed["code"], seed["destination"]) == ("failed", "destination_changed", DESTINATION)
    # Nothing is known to have changed, so the message doesn't say it did.
    assert seed["error"] == SEED_NOT_CONFIRMED.format(destination=DESTINATION)
    assert "changed" not in seed["error"]
    assert provider.calls == []


def test_a_refused_seed_doesnt_ask_to_start_again(client, app, headers, dataset_id, fake_redis, provider):
    # Active learning is already running, so Start can't be pressed again; the
    # panel adds that the first batch stays in random order.
    _ack(client, headers, dataset_id)
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    app.config["LLM_SHARED_ENDPOINT"] = {
        **app.config["LLM_SHARED_ENDPOINT"],
        "base_url": "https://elsewhere.test/v1",
        "destination": "elsewhere.test",
    }

    _run_seed_job(fake_redis)

    error = state(client, headers, dataset_id)["seed"]["error"]
    assert error == SEED_DESTINATION_CHANGED.format(destination="elsewhere.test")
    assert "start" not in error.lower()
    assert "random order" not in error


def test_a_seed_whose_own_key_moved_to_another_host_sends_nothing(
    client, app, headers, dataset_id, fake_redis, provider, monkeypatch
):
    monkeypatch.setattr(access, "_is_public", lambda host: True)
    monkeypatch.setattr(llm_routes, "_check_with_provider", lambda *args: None)

    def save_key(base_url):
        resp = client.put(
            "/api/llm/key", json={"api_key": "sk-own", "base_url": base_url, "model": "my-model"}, headers=headers
        )
        assert resp.status_code == 200, resp.get_json()

    save_key("https://api.example.org/v1")
    resp = client.post(
        f"/api/llm/datasets/{dataset_id}/acknowledgement", json={"destination": "api.example.org"}, headers=headers
    )
    assert resp.status_code == 200, resp.get_json()
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    [job] = _queued(fake_redis)
    assert (job["mode"], job["destination"]) == ("byok", "api.example.org")
    save_key("https://other.example.net/v1")

    _run_seed_job(fake_redis)

    seed = state(client, headers, dataset_id)["seed"]
    assert (seed["status"], seed["code"], seed["destination"]) == (
        "failed",
        "destination_changed",
        "other.example.net",
    )
    assert provider.calls == []
    assert LLMSuggestion.query.count() == 0


def test_an_llm_seed_records_the_host_it_checked(client, headers, dataset_id, fake_redis):
    _ack(client, headers, dataset_id)
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    [job] = _queued(fake_redis)
    assert job["host"] == "llm.test"


def test_a_seed_whose_shared_endpoint_moved_under_the_same_name_sends_nothing(
    client, app, headers, dataset_id, fake_redis, provider
):
    # The shared key's destination names its host, so the same label on another host differs.
    _ack(client, headers, dataset_id)
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    app.config["LLM_SHARED_ENDPOINT"] = {
        **app.config["LLM_SHARED_ENDPOINT"],
        "base_url": "https://elsewhere.test/v1",
    }

    _run_seed_job(fake_redis)

    moved = f"{DESTINATION} (elsewhere.test)"
    seed = state(client, headers, dataset_id)["seed"]
    assert (seed["status"], seed["code"], seed["destination"]) == ("failed", "destination_changed", moved)
    assert seed["error"] == SEED_DESTINATION_CHANGED.format(destination=moved)
    assert provider.calls == []
    assert LLMSuggestion.query.count() == 0


def test_a_seed_whose_acknowledgement_was_withdrawn_is_not_called_a_change(
    client, app, headers, dataset_id, fake_redis, provider
):
    _ack(client, headers, dataset_id)
    assert _start_llm_seed(client, headers, dataset_id).status_code == 201
    LLMAcknowledgement.query.delete()
    db.session.commit()

    _run_seed_job(fake_redis)

    seed = state(client, headers, dataset_id)["seed"]
    assert (seed["status"], seed["code"], seed["destination"]) == ("failed", "destination_changed", DESTINATION)
    assert seed["error"] == (
        f"BAIGLE couldn't confirm that this project's text may be sent to {DESTINATION}, so "
        "nothing was sent. Confirm it before using AI suggestions again."
    )
    assert provider.calls == []
