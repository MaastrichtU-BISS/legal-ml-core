# legal-ml-core

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/shashankmc/legal-ml-core/actions/workflows/ci.yml/badge.svg)](https://github.com/shashankmc/legal-ml-core/actions/workflows/ci.yml)

Core ML feature for BAIGLE-style legal-ML apps — dataset management, model
training/prediction/explanation, visualization, EDA, annotation, and
experiment monitoring — as an installable Flask package, extracted from the
`reducing_digital_divide` monorepo.

This package is the single source of truth for the ML feature's SQLAlchemy
models and compute engine, shared between the Flask API process and a
separate worker process (previously two independent, drifting
representations of the same database schema).

## What's in scope

- Dataset upload/validation/preview/EDA
- Model catalog, configuration, training, prediction, LIME/SHAP explanation
- Visualization (performance metrics, confusion matrix, clustering, topic modeling, model comparison)
- Annotation task queue
- Active learning: holdout, seed batch, five query strategies, user-triggered
  retrain and pool scoring on the worker
- Summarization: extractive (sumy) and abstractive (HuggingFace) text
  summaries as a queued operation, folded in from `legal-summarizer-service`
- Experiment monitoring: per-training-job metric time series (dense for the
  HuggingFace Trainer path, coarse phase markers for classical sklearn
  algorithms) and cross-run hyperparameter-vs-performance comparison
- LLM annotation: suggestions for a batch or a whole dataset, through one
  OpenAI-compatible adapter, with a host-gated shared key or a user's own key
- Pluggable ownership: opaque `owner_id` scoped by a Keycloak subject, a host
  resolver, or nothing (single-tenant) — no local user table required

Out of scope (stays in the host app): auth, generic project CRUD, and the
unrelated "learning platform" tutorials feature (including its sandboxed
code-execution/package-installation queues).

## Active learning

A user-driven loop for single-label text classification, under
`/api/active-learning`. `POST /datasets/<id>/start` draws the holdout once and
shuffles a random seed batch. The queue then serves by score. Nothing retrains by
itself: the state reports `retrain.suggested` once a batch of new labels exists
and every label has its minimum, and `POST /datasets/<id>/retrain` trains. The
worker then rescores the pool on `scoring_queue`, so the queue reorders.

The first batch can instead be suggested by an LLM (`seed_source: "llm"`), so a
rare label is in it from the start. The LLM labels three batches' worth of the
random order on the worker, and the first batch is taken from that, each
suggested label in turn, rarest first; every item in it comes with its
suggestion. It needs labels named on the Dataset, the same access and
acknowledgement as LLM annotation, and `confirm_estimate: true` after
`POST /datasets/<id>/seed-estimate`. The state's `seed` reports the job. If the
job fails, the random order stays.

A Dataset that does not name its labels can get one wrong by a typo, so
`PUT /datasets/<id>/labels` corrects a typed label on every saved item. With a loop
started, every way to train keeps the minimum per label, not only `retrain`.

Held-out rows are never queued, trained on or sent to an LLM, and are not drawn
from rows an LLM has touched. Metrics come from
them (`metrics.verification == "holdout"`). With the holdout off or too few of
its rows labelled, or with a Model that has no `predict_proba` over a vectorizer
(a transformer), `metrics.verification` is `not_independently_verified`, and a UI
must show that instead of a grade. `GET queue/next?holdout=1` serves held-out
items for labelling and `POST /datasets/<id>/verify` grades the saved model.

Host config: `LEGAL_ML_AL_STRATEGIES` (allowed list, default all five),
`LEGAL_ML_AL_DEFAULT_STRATEGY` (default `prediction_entropy`),
`LEGAL_ML_AL_BATCH_SIZE` (20), `LEGAL_ML_AL_MIN_PER_CLASS` (5, also the floor),
`LEGAL_ML_AL_CAP_BATCHES` (5: past this many batches of labels, a class short of
its minimum no longer holds training back),
`LEGAL_ML_AL_HOLDOUT_PERCENT` (20), `LEGAL_ML_AL_SCORING_STALE_SECONDS` (3600, how
long a round waits for the scoring worker before it is called lost),
`LEGAL_ML_SCORING_QUEUE` (`scoring_queue`, the same name passed to
`run_ml_worker(scoring_queue=...)`).

## Creating a dataset from a file

The upload route is a thin wrapper over `create_dataset`, which hosts can call
directly to bring data in another way (an import job, for example), so every
dataset passes the same checks:

```python
from legal_ml_core import DatasetInvalid, create_dataset

try:
    dataset = create_dataset(
        owner_id=user_id, file_path=path, name="LEDGAR sample", description="",
        task_type="classification", annotation_mode=False, labels=None,
    )
except DatasetInvalid as refused:
    ...  # str(refused) is safe to show a student
```

The caller owns the file: `create_dataset` neither moves nor deletes it. Any
other exception is a bug or an outage and is left to the host.

The row cap is 1,000 unless the host sets `LEGAL_ML_MAX_ROWS` to a whole number,
or to a function returning one. A function is read on every upload, so a cap an
admin changes applies at once. A cap of 0 or less raises `ValueError`.

## Exporting a Model for publishing

`request_model_export(redis_client, model, texts)` asks the worker to export a
classification Model in a format safe to publish (BAIGLE #69), and waits up to
110 seconds. The API process cannot do it itself: a saved Model's preprocessor
needs nltk and a transformer needs torch. The worker writes, to
`<model storage>/export_<model id>/`:

- scikit-learn: `model.skops` (vectorizer and classifier), or transformers:
  `model.safetensors`, `config.json` and the tokenizer files;
- `preprocessing.json`: the text cleaning, the labels in output order, the
  library versions, and for skops the types the file may contain;
- `predict.py`: a reference script that cleans text and predicts with only
  those files.

It then runs that `predict.py` on `texts` and compares it with the platform's own
predictions. The answer is `{"directory", "files", "round_trip": {"ok", "detail",
"compared"}}`; publish only when `ok`. The request travels on the prediction
queue as `{"action": "export", ...}`, so no extra worker loop is needed.

## Annotation format

A saved annotation is a
[vue-legal-annotation-kit](https://github.com/shashankmc/vue-legal-annotation-kit)
Assignment. `GET /api/annotation/tasks/<id>/assignment` opens a task with its
text, Assignment, labels and annotation level (`document` for the single-label
types, `word` for NER); `PUT` saves one. The Assignment is stored as sent in
`annotation_payload`, and the label training reads, `annotation_label`, is
derived from it in `legal_ml_core.annotation_format`:

- **Single-label types:** exactly one document tag, from the Dataset's labels if
  it names them. The tag's label is the label.
- **NER:** spans inside the text that do not overlap, saved as the entity list
  `[{text, start, end, type}]` in text order.

A broken rule is a 400 that says which.

Every row with text has a task. A row the uploaded file labels starts labelled
(`label_source: file`, the file's value kept in `file_label`), so it trains as is
and can be reviewed and changed; `GET /api/annotation/projects/<id>/tasks?status=annotated&label=…&limit=…&offset=…`
lists labelled items for review. NER files name types, not spans, so their rows
stay pending, with the types as `hint` on the assignment. Anything else that sets a label (the
plain `/save`, confirming an LLM suggestion) replaces the Assignment, which is
then rebuilt from the label when opened, as it is for tasks saved before the
payload existed; correcting a typed label renames it inside the Assignment.

`PUT /api/datasets/<id>/label-set` with `{"labels": [...]}` names a
single-label Dataset's labels after upload, for example one uploaded without a
label list or imported from a library, so LLM labelling can run on it. It
returns `{dataset}` as `GET` does. Names are trimmed; it needs 2 to 50 of them,
each 1 to 100 characters, none equal ignoring case. Until an item is labelled
the list may be replaced; after that it must keep every label an annotated task
has, from any source, and may only add labels or change unused ones. Other task
types, and any other body, get a 400 with a plain message. The LLM prompt and
active-learning state are left alone; label definitions are saved through
`PUT /api/llm/datasets/<id>/prompt`. Bulk accept skips any pending LLM
suggestion for a label the Dataset no longer names. Once a Dataset names its
labels, typed labels can no longer be corrected with `PUT /datasets/<id>/labels`,
so fix typos in typed labels before naming them; every used label is kept
exactly as saved (case and surrounding spaces included).

`POST /api/datasets/<id>/practice-copy` makes an unlabelled copy of a labelled
single-label Dataset, to practise labelling on while the original keeps its
labels. The copy, returned as `{dataset}` with status 201, has the same owner,
project, text and label list, is named "<original> (practice)", records the
original as `origin_dataset_id`, and gets the original's current prompt as its
prompt version 1. Its file has only the text and a blank label column, and every
row is a pending task. Other task types, and a Dataset with no labels yet, get a
400 with a plain message.

### Exchanging annotations as kit JSON

`GET /api/datasets/<id>/annotations/export` downloads a Dataset's annotation
tasks as kit TaskData: one document per task, with an assignment for each
labelled one. `POST /api/datasets/import/legal-annotation-kit` (multipart:
`file`, `name`, `description`) makes a Dataset from such a file, for example one
exported from Legal Blocks. Document-level tasks become classification, span
tasks NER. Each kept assignment is saved on its task as a human label, so the
Dataset trains at once and relations, confidence and metadata survive an export
and re-import. A document with several assignments keeps the finished one with
most annotations; the response counts the rest as `set_aside`.

## LLM annotation

Everything under `/api/llm` is described in `docs/openapi.yaml`. Suggestions never
become labels by themselves: a human confirms them, or bulk-accepts after an
agreement check. Single-label classification only.

The package holds no policy. A host configures:

```python
app.config["FEATURE_GATE"] = lambda feature, claims: my_policy(feature, claims)
app.config["LLM_SHARED_ENDPOINT"] = {
    "base_url": "https://openrouter.ai/api/v1",
    "api_key": os.environ["OPENROUTER_API_KEY"],
    "model": "...",
    "destination": "OpenRouter",  # shown to users before their text is sent
    "extra_body": {"provider": {"zdr": True, "data_collection": "deny"}},
}
app.config["LLM_ENCRYPTION_KEY"] = os.environ["LLM_ENCRYPTION_KEY"]  # Fernet key
```

- The shared key needs a token whose `email_verified` is `true` **and** a gate that
  says yes. Without a `FEATURE_GATE`, nobody gets it. In `AUTH_MODE="platform"` the
  host must put `email_verified` in the tokens it signs.
- For llama.cpp or vLLM, point `base_url` at the server and drop `extra_body`. The
  endpoint counts as configured only with an `api_key`, so use any non-empty value
  for a server without auth.
- The worker reads the same settings from the environment: `LLM_SHARED_BASE_URL`,
  `LLM_SHARED_API_KEY`, `LLM_SHARED_MODEL`, `LLM_SHARED_DESTINATION`,
  `LLM_SHARED_EXTRA_BODY` (JSON) and `LLM_ENCRYPTION_KEY`.
- Users consent to the shared key as `"<destination> (<host>)"`, e.g.
  `OpenRouter (openrouter.ai)`, so moving its `base_url` to another host or port
  asks each project again.
- `USAGE_METER` replaces the default DB counter (`LLM_MONTHLY_TOKEN_CAP`, default
  200000). Pass the same kind to `run_ml_worker(usage_meter=...)`.
- `LLM_BYOK_ALLOWED_HOSTS` limits where users' keys may go. Unset, any public https
  host is allowed.
- `POST /api/llm/models` lists a provider's chat models, so a host can check a
  key before saving it and offer a model list instead of a typed id. Send
  `{base_url, api_key}` (the key is never stored) or `{use_saved_key: true}`.
  The base URL passes the same check as a saved key and may not have a query
  or fragment; the key must be printable ASCII without whitespace, at most 512
  characters. The key goes only in `Authorization: Bearer` (Anthropic also
  gets `anthropic-version`), and OpenRouter, which lists models to any key, is
  asked `GET /key` first. The request runs over urllib3 with no redirects,
  `Accept-Encoding: identity` (a compressed body is refused, never inflated),
  a 2 MB cap and one `max(1, min(LLM_TIMEOUT_SECONDS, 15))`-second deadline
  over each connection attempt, the TLS handshake, the headers and the body.
  The DNS lookup isn't covered: it is left to the system resolver, and
  bounding it is a tracked follow-up. Refusals carry a `code` (`key_rejected`,
  `provider_unreachable` with a 502, also for 408, 429 and 5xx,
  `listing_unsupported`, `no_saved_key`, `saved_key_unreadable`,
  `base_url_refused`, `invalid_request`). It is not rate limited here; the
  host should limit it.
- `PATCH /api/llm/key` with exactly `{model}` changes a saved key's model
  without sending the key again, for a host whose browser never holds it.
  Only the model changes; the key is not decrypted or returned. It answers
  `{base_url, model}` like `PUT`, 400 `invalid_request` for any other body
  (a blank model, one over 255 characters after trimming, one with a NUL,
  extra or repeated fields, or a body not sent as `application/json`), and 404 `no_saved_key` when there is no saved key, or it was
  removed meanwhile.
- Call `purge_owner_llm_data(owner_id)` from account erasure.
- `LLM_AUDIT_HOOK`, a callable `(event, owner_id, **fields)`, receives each new
  acknowledgement for the host's audit log.

Other settings and defaults are in `llm/config.py`.

## Installing

The API and the worker need different installs. The worker trains, predicts and
explains, which needs torch, transformers, shap, lime and nltk; the API does not.

```bash
# API process
pip install "legal-ml-core @ git+https://github.com/shashankmc/legal-ml-core.git@<tag>"

# Worker process: CPU torch first, or PyPI serves the CUDA build, several GB larger
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "legal-ml-core[compute] @ git+https://github.com/shashankmc/legal-ml-core.git@<tag>"
```

Importing `legal_ml_core` or mounting it with `init_ml_feature` never loads the
training stack. `run_ml_worker` loads it on first use, and raises
`ModuleNotFoundError` where the `[compute]` extra is missing.

## Installing into a host Flask app

A host that has its own models owns the `SQLAlchemy` handle, built on this
package's shared `MLBase`:

```python
from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from legal_ml_core import MLBase, init_ml_feature
import redis

app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = "postgresql://..."

db = SQLAlchemy(model_class=MLBase)   # host owns the handle, on the shared base
db.init_app(app)

# Host models subclass MLBase too, so they share one registry with the package:
#   from legal_ml_core import MLBase
#   class Project(MLBase): ...

redis_client = redis.Redis.from_url("redis://...")
init_ml_feature(app, redis_client, model_storage_path="/app/models", db=db)
```

An **ML-only host** with no models of its own can skip the handle and let the
package use its default one (pass `db=None`, or just call
`from legal_ml_core import db; db.init_app(app)` — `db` is a proxy onto the
package's default handle):

```python
from legal_ml_core import db, init_ml_feature
db.init_app(app)
init_ml_feature(app, redis_client, model_storage_path="/app/models")  # db omitted
```

**Ownership is pluggable and needs no local user table.** ML rows carry an
opaque `owner_id`, resolved by an `OwnerRef` strategy. The default,
`KeycloakOwnerRef`, uses the token `sub` — so a host that authenticates with
Keycloak needs no `users`/`projects` tables at all:

```python
app.config["OWNER_REF"] = KeycloakOwnerRef()          # default; sub is the owner
# or: HostModelOwnerRef(lambda payload: my_resolver(payload))  # host user model
# or: NoOwnerRef()                                            # single-tenant, no auth
```

**Authentication is selected by `AUTH_MODE`:**

- `"keycloak"` (default) — verifies an RS/ES-signed Keycloak access token
  against `AUTH_ISSUER` / `AUTH_AUDIENCE` (JWKS from `AUTH_JWKS_URI` or the
  issuer). Never accepts HS256.
- `"platform"` — the host (e.g. Legal Blocks) signs one short-lived HS256 token
  per forwarded request; its `sub` is the owner, so each platform user's data
  is isolated without Keycloak. Tokens must carry a string `sub`, `iat` and
  `exp`, with `exp - iat` at most 60 seconds; RS256 and other algorithms are
  rejected. Bad, expired or missing tokens get a 401 and a log line.
  `OWNER_REF = NoOwnerRef()` is refused in this mode (no shared owner).
- `"none"` — no token; requires `LEGAL_ML_ALLOW_NO_AUTH = True`.

The platform secret's location is the host's concern; the package reads it at
request time (so the host may create it after this service starts):

```python
app.config["AUTH_MODE"] = "platform"
app.config["LEGAL_ML_PLATFORM_SECRET"] = "..."                 # the value, or
app.config["LEGAL_ML_PLATFORM_SECRET_FILE"] = "/run/ml-secret/secret"  # a path
```

The value wins over the file. If neither yields a secret the request gets a 503
naming where the secret was expected (e.g. `platform secret not found at
/run/ml-secret/secret`), so a deployment problem never looks like a sign-in
problem.

Projects are optional, selected by `PROJECT_SCOPE`:

- `"none"` (default) — a non-empty `project_id` is an opaque reference the host
  owns; the package never validates it.
- `"host_table"` — the host installs a `PROJECT_VALIDATOR(session, project_id,
  owner_id) -> bool` callable (BAIGLE's path; it has its own `projects` table).
- `"package_table"` — the package validates against its own optional
  `ml_projects` table (`MLProject`), for a self-contained host that wants
  grouping without bringing a model.

> The earlier hard foreign keys into `users`/`projects` (and the stub tables the
> worker used to fabricate) were removed in the reusability refactor; see
> `docs/legal-ml-core-reusability-plan.md` in the BAIGLE repo.

**Registry sharing contract.** All models — the package's and the host's — must
be attached to **one** declarative base: `legal_ml_core.db.MLBase`. Build your
handle as `SQLAlchemy(model_class=MLBase)` and subclass `MLBase` for your own
models; do **not** construct a second independent `SQLAlchemy()` on a different
base — two such handles never share a registry. `init_ml_feature` enforces this
by checking that the handle's metadata is `MLBase`'s. (Flask-SQLAlchemy derives
its own base class from `model_class`, so `db.Model is not MLBase`; the thing
that must match is the metadata, which is what the check compares.)

## Packaged into host images

Hosts commonly vendor this package into more than one image (e.g. a Flask API
image and a separate worker image). Because the package is copied at build time,
a change here only takes effect after **every** image that vendors it is
rebuilt — rebuilding just the API image leaves a stale worker running the old
models. Rebuild all of them (in BAIGLE, `docker compose build` with no service
argument).

## Running the worker

Install the package with its `[compute]` extra wherever this runs (see Installing).

```python
from legal_ml_core import run_ml_worker

run_ml_worker(
    redis_url="redis://...",
    database_url="postgresql://...",
    model_storage_path="/app/models",
)
```

This starts the training/prediction/explanation/summarization queue-consumer
threads, and downloads NLTK's `punkt` data on start if it is missing. It
does **not** include the learning-platform's code-execution/package-install
queues — a host app composing its own worker process should run those
alongside this, in the same process, using its own code.

**Liveness.** While a job trains, the worker beats a per-job heartbeat key
every 15s, and a process-wide liveness key while it is up. The API treats a
`running` job with no beat for `LEGAL_ML_HEARTBEAT_STALE_SECONDS` (Flask config,
default 120) as dead and marks it failed, and tells queued jobs that the
training service isn't running when the worker key is that stale. The worker's
own window is `run_ml_worker(liveness=legal_ml_core.liveness.LivenessTimings(stale_after=...))`, also
120s by default; keep the two equal.

```python
app.config["LEGAL_ML_HEARTBEAT_STALE_SECONDS"] = 120  # default
```

## Monitoring settings

Each training run is monitored by the settings under `parameters.monitoring`. A
setting a run leaves out takes the host's default from `LEGAL_ML_MONITORING`,
else the package's:

```python
app.config["LEGAL_ML_MONITORING"] = {
    "log_every_n_steps": 10,   # how often fine-tuning logs, in steps
    "eval_strategy": "epoch",  # or "steps", every eval_steps
    "eval_steps": 100,
    "include": ["*"],          # name globs of the points to store
    "exclude": [],             # name globs of the points not to store
    "learning_curve": False,   # classical classifiers: learning curve, slower
    "system_metrics": False,   # record memory, GPU, speed and time left
    "flush_every_points": 50,  # write waiting metric points once this many wait
    "flush_every_seconds": 2.0,  # or once the oldest has waited this long
}
```

Stage markers (`training_started`, `model_saved`, ...) are always stored. A bad
setting in a run is refused with a 400 whose `field` is `monitoring.<setting>`; a
bad host default stops `init_ml_feature`. Each run records the settings it used
under `parameters.monitoring`.

With `learning_curve` on, a classical Text Classification algorithm is also
fitted on growing parts of its training split (10%, 25%, 50%, 75% and all of
it). Each fit stores `learning_curve_train_accuracy` (group `train`) and
`learning_curve_eval_accuracy` (group `eval`), with the part's size as
`training_step`. Logistic regression also stores `loss` and `eval_loss` after up
to 12 growing numbers of iterations, with the iteration as `training_step`.
Training takes several times longer, so it is off by default. A Stop is
honoured between fits.

With `system_metrics` on, a run records `system` points: `memory_mb` (the worker
process's memory), `gpu_memory_mb` and `gpu_use_percent` when CUDA is available,
`samples_per_second` and, for fine-tuning, `seconds_remaining`. Fine-tuning takes
them every `log_every_n_steps`; a classical run takes them at each stage, and its
speed over the fit of the model it keeps, in training rows a second. Preparing the
text, scoring and a learning curve's extra fits are not counted. Memory comes from psutil when it is installed, else from
the standard library; GPU use needs pynvml.

## Summarization

Folded in from `legal-summarizer-service` (and its `vue-legal-summarizer`
frontend, now part of `vue-legal-ml-builder`). Same algorithms, run by this
package's worker on `summarization_queue`; job state is a Redis key
(`summary_status_{request_id}`, 1 h TTL), not a database row.

| Route | |
|---|---|
| `POST /api/summarize` | Queue a summary. Body: `input_text` (required), `summary_length` (`short`/`medium`/`long` or a target word count, 1-5000), `priority` (`relevance`, `readability`, each 0-1), `model`, optional `request_id`. Answers 202 with the job's status. |
| `GET /api/summarize/<request_id>` | Status: `queued` → `processing` → `complete` (with `summarized_text`) or `error`. Only the job's owner sees it; anyone else gets 404. A queued job carries `status_message` when no worker is running. |
| `GET /api/summarize/models` | The catalogue: extractive `lex_rank` (default), `lsa`, `text_rank`, `luhn`, `edmundson`; abstractive `hf:` models; whether abstractive is available. |

Clients poll; there is no SSE stream. A 400 carries `error` and `field` (the body field to fix). `models` is not a
valid `request_id`. Unknown models are rejected with 400
(the old service silently fell back to LexRank), and a request can only name
an `hf:` model the deployment offers, so no caller can make the worker
download an arbitrary hub model.

```python
app.config["LEGAL_ML_SUMMARIZATION_HF_MODELS"] = ["sshleifer/distilbart-cnn-12-6"]  # default: the three in compute/summarization.py; [] turns abstractive off
app.config["LEGAL_ML_SUMMARIZATION_MAX_INPUT_CHARS"] = 500_000                    # default
```

Abstractive models are downloaded into the Hugging Face cache on first use and
kept in memory by the worker. Training a summarization model is a separate
matter and is still refused (`UNSUPPORTED_TASK_TYPES`).

## Experiment monitoring limitation

Per-step training curves (`TrainingMetricPoint`, polled via
`GET /training/<job_id>/metrics`) are only dense/real for the HuggingFace
`Trainer` path (LegalBERT/RoBERTa fine-tuning), which has a genuine
epoch/step loop. Classical sklearn algorithms (SVM, decision tree, random
forest, naive Bayes, logistic regression, KMeans/agglomerative/DBSCAN,
LDA/NMF) fit synchronously with no epoch loop, so they only get coarse phase
markers (`preprocessing_started`, `preprocessing_done`, `training_started`,
`training_done`, `model_saved`), unless `monitoring.learning_curve` adds a
learning curve to a Text Classification run (see Monitoring settings). Cross-run hyperparameter-vs-performance
comparison (`GET /visualization/parameter-comparison`) works uniformly
across all model types since it's retrospective, reading already-stored
`Model.parameters`/`TrainingJob.metrics`.

## API and data formats

- [`docs/openapi.yaml`](docs/openapi.yaml): OpenAPI 3.1 description of every
  HTTP route `init_ml_feature` registers (kept in sync by
  `tests/test_openapi.py`).
- [`docs/data-formats.md`](docs/data-formats.md): dataset upload columns per
  task type, and how trained models are stored and exported.

## Development

```bash
pip install -e ".[test]"
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for tests, releases and citation
metadata, and [CHANGELOG.md](CHANGELOG.md) for what changed in each version.

## How to cite

If you use legal-ml-core in research or teaching, please cite it. The
citation metadata is in [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this
repository" button reads it); [`codemeta.json`](codemeta.json) carries the
same metadata in CodeMeta form.

> Chakravarthy, S. (2026). *legal-ml-core* (Version 0.10.0) [Computer
> software]. Maastricht University. https://github.com/shashankmc/legal-ml-core

**DOI:** not yet assigned. Once the repository is connected to Zenodo, each
GitHub release will be archived there and its DOI (and a DOI badge) will be
added to this section and to `CITATION.cff`.

The user interface for this backend is
[vue-legal-ml-builder](https://github.com/shashankmc/vue-legal-ml-builder);
cite both if you use both.

## License

[MIT](LICENSE) © 2026 Shashank Chakravarthy, Maastricht University.
