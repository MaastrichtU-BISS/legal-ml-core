import json
import os
import uuid

import fakeredis
import pytest
from flask import Flask

from legal_ml_core import db, init_ml_feature


@pytest.fixture
def fake_redis():
    return fakeredis.FakeStrictRedis(decode_responses=True)


@pytest.fixture
def app(fake_redis, tmp_path):
    app = Flask(__name__)
    app.config.update(
        TESTING=True,
        SQLALCHEMY_DATABASE_URI="sqlite:///:memory:",
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        AUTH_ISSUER="https://keycloak.test/realms/biss",
        AUTH_AUDIENCE="baigle",
        UPLOAD_FOLDER=str(tmp_path / "uploads"),
        MODEL_FOLDER=str(tmp_path / "models"),
    )
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["MODEL_FOLDER"], exist_ok=True)

    db.init_app(app)
    init_ml_feature(app, fake_redis, app.config["MODEL_FOLDER"], db=db)

    # Ownership defaults to the Keycloak subject claim (no local users table);
    # tests use TEST_USER_ID as both the token `sub` and the owner id.
    #
    # Projects are a host concern. These tests install a trivial validator that
    # recognises ids recorded in a set, mirroring how a real host would plug in
    # its own project table — without the package carrying a `projects` table.
    app.config["PROJECT_VALIDATOR"] = (
        lambda session, project_id, owner_id: (project_id, owner_id)
        in app.config.setdefault("_known_projects", set())
    )

    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


TEST_USER_ID = "11111111-1111-1111-1111-111111111111"

# Test tokens use the same `test-token::<json claims>` convention as the host
# backend's suite; `verify_bearer_token` is patched below to read the claims
# directly, so no real Keycloak realm is needed.
_TEST_CLAIMS = {
    "sub": TEST_USER_ID,
    "iss": "https://keycloak.test/realms/biss",
    "aud": "baigle",
    "preferred_username": "tester",
    "email": "tester@example.com",
}


@pytest.fixture(autouse=True)
def _fake_oidc(monkeypatch):
    import legal_ml_core.auth as auth

    def verify(token):
        if not token.startswith("test-token::"):
            raise auth.AuthError("Invalid access token")
        return json.loads(token.split("::", 1)[1])

    monkeypatch.setattr(auth, "verify_bearer_token", verify)


@pytest.fixture(autouse=True)
def _fresh_allowance_cache():
    """OpenRouter's /key answers are kept a minute in process; no test sees another's."""
    from legal_ml_core.llm.models_list import clear_allowance_cache

    clear_allowance_cache()
    yield
    clear_allowance_cache()


@pytest.fixture
def ids_load_as_uuids(monkeypatch):
    """Ids are uuid.UUID once Start or the seed sizes its job, as on Postgres (BAIGLE #241).

    The host's tables have native uuid columns, which psycopg2 loads as
    uuid.UUID; SQLite gives strings. The swap comes after the job's queries, so
    SQLite never has to bind a UUID. Only the calls that queue a job
    (``provider_allowance=False``) swap, so an Estimate before Start leaves the
    rows alone. Returns the swapped rows: a test asserts it is not empty, so a
    refactor that stops calling ``_estimate`` through the module can't pass
    without ever meeting a UUID.
    """
    from sqlalchemy.orm.attributes import set_committed_value

    from legal_ml_core.routes import llm as llm_routes

    estimate = llm_routes._estimate
    swapped = []

    def as_on_postgres(dataset, *args, **kwargs):
        tasks, body = estimate(dataset, *args, **kwargs)
        if kwargs.get("provider_allowance", True) is False:
            dataset.al_config  # the seed reads it later; load it by the string id
            for row in (dataset, *tasks):
                if not isinstance(row.id, uuid.UUID):
                    set_committed_value(row, "id", uuid.UUID(row.id))
                    swapped.append(row)
        return tasks, body

    monkeypatch.setattr(llm_routes, "_estimate", as_on_postgres)
    return swapped


@pytest.fixture
def auth_headers():
    return {"Authorization": f"Bearer test-token::{json.dumps(_TEST_CLAIMS)}"}
