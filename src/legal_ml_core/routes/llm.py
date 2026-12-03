"""LLM assistance API: access, keys, prompts, suggestions and standalone jobs."""
import json
import logging
import re
import uuid
from datetime import datetime
from urllib.parse import urlsplit

from flask import Blueprint, current_app, jsonify, request
from sqlalchemy import func, select

from ..annotation_queue import queue_order
from ..auth import get_jwt, get_jwt_identity, jwt_required
from ..db import db
from ..llm.access import (
    CredentialError,
    acknowledgement,
    acknowledgement_scope,
    decrypt_key,
    encrypt_key,
    resolve_credential,
    shared_key_allowed,
    validate_byok_url,
)
from ..llm.client import LLMError, ProviderRateLimited
from ..llm.config import float_setting, int_setting, shared_endpoint
from ..llm.models_list import (
    FREE_TIER_DAILY_REQUESTS,
    MESSAGES as LISTING_MESSAGES,
    ModelListError,
    forget_openrouter_allowance,
    list_chat_models,
    openrouter_free_allowance,
)
from ..llm.prompts import (
    PromptRejected,
    check_template,
    parse_scope_verdict,
    scope_messages,
)
from ..llm.suggest import (
    CONFIRMED_SOURCES,
    BudgetExhausted,
    METER_DOWN_MESSAGE,
    call_metered,
    current_prompt,
    estimate_job_tokens,
    is_free_credential,
    remaining_tokens,
    suggest_tasks,
)
from ..models import (
    AnnotationTask,
    Dataset,
    LLMAcknowledgement,
    LLMCredential,
    LLMPrompt,
    LLMSuggestion,
)
from ..queue_contract import claim_llm_job, llm_job_status_key, release_llm_job

llm_bp = Blueprint("llm", __name__)
logger = logging.getLogger(__name__)

# Single-label only for now: these are the tasks that train a classifier.
SUPPORTED_TASK_TYPES = {
    "classification",
    "document_classification",
    "judgment_prediction",
}


class ApiError(Exception):
    def __init__(self, status, message, code=None, **extra):
        super().__init__(message)
        self.status = status
        self.body = {"error": message, **({"code": code} if code else {}), **extra}


@llm_bp.errorhandler(ApiError)
def _api_error(error):
    return jsonify(error.body), error.status


@llm_bp.errorhandler(CredentialError)
def _credential_error(error):
    return jsonify({"error": str(error), "code": "credential_unusable"}), 400


@llm_bp.errorhandler(LLMError)
def _llm_error(error):
    return jsonify({"error": str(error), "code": "llm_failed"}), 502


@llm_bp.errorhandler(ProviderRateLimited)
def _provider_rate_limited(error):
    # Registered for the subclass, so it wins over the LLMError handler above.
    response = jsonify(
        {
            "error": str(error),
            "code": "provider_rate_limited",
            "retry_after": error.retry_after,
            "daily": error.daily,
        }
    )
    if error.retry_after is not None:
        response.headers["Retry-After"] = str(error.retry_after)
    return response, 429


@llm_bp.errorhandler(BudgetExhausted)
def _budget_error(error):
    return (
        jsonify(
            {
                "error": "You've reached the monthly limit. Add your own API key to continue.",
                "code": "budget_exhausted",
                "byok_available": True,
            }
        ),
        429,
    )


def _owner():
    return str(get_jwt_identity())


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _dataset(dataset_id):
    """Not-found and not-yours are deliberately indistinguishable."""
    dataset = Dataset.query.filter_by(id=dataset_id, owner_id=_owner()).first()
    if dataset is None:
        raise ApiError(404, "Dataset not found")
    return dataset


def _labelable_dataset(dataset_id):
    dataset = _dataset(dataset_id)
    if dataset.task_type not in SUPPORTED_TASK_TYPES:
        raise ApiError(400, "LLM annotation supports single-label classification only.")
    labels = dataset.labels
    if not isinstance(labels, list) or len(labels) < 2:
        raise ApiError(400, "Define at least two labels for this dataset first.")
    return dataset


def _credential():
    credential = resolve_credential(_owner(), get_jwt())
    if credential is None:
        raise ApiError(
            403,
            "LLM access isn't available for this account. Add your own API key to use it.",
            code="no_llm_access",
            byok_available=True,
        )
    return credential


def _ready_credential(dataset):
    """A usable credential whose destination this project has acknowledged."""
    credential = _credential()
    if acknowledgement(_owner(), acknowledgement_scope(dataset), credential.destination) is None:
        raise ApiError(
            409,
            f"Confirm that this project's text may be sent to {credential.destination}.",
            code="acknowledgement_required",
            destination=credential.destination,
        )
    return credential


def _pending_filters(dataset):
    return (
        AnnotationTask.dataset_id == dataset.id,
        AnnotationTask.status == "pending",
        # An LLM label on a held-out item would grade the model against the LLM.
        AnnotationTask.is_holdout.is_(False),
    )


def _pending_tasks(dataset, task_ids=None, limit=None):
    query = AnnotationTask.query.filter(*_pending_filters(dataset))
    if task_ids is not None:
        if not isinstance(task_ids, list):
            raise ApiError(400, "task_ids must be a list.")
        query = query.filter(AnnotationTask.id.in_(task_ids))
    query = queue_order(query)
    if limit is not None:
        query = query.limit(limit)
    return query.all()


@llm_bp.route("/status", methods=["GET"])
@jwt_required()
def status():
    owner_id = _owner()
    claims = get_jwt()
    key = LLMCredential.query.filter_by(owner_id=owner_id).first()
    # Whether this deployment offers a shared key at all, apart from whether
    # this account may use it. Nothing about the key itself is returned.
    shared_configured = shared_endpoint() is not None
    shared_allowed = shared_key_allowed(claims) and shared_configured

    credential = None
    try:
        credential = resolve_credential(owner_id, claims)
    except CredentialError as exc:
        current_app.logger.info("stored LLM key unusable: %s", exc)

    body = {
        "mode": credential.mode if credential else "none",
        "destination": credential.destination if credential else None,
        "model": credential.model if credential else None,
        "shared_key_allowed": shared_allowed,
        "shared_key_configured": shared_configured,
        "key": {"base_url": key.base_url, "model": key.model} if key else None,
        "remaining_tokens": None,
        # The most items one POST .../suggestions may ask for.
        "max_sync_tasks": int_setting("LLM_MAX_SYNC_TASKS"),
        # False only when the shared key is the credential but its usage meter
        # could not be asked: it is still the key this account would use, so
        # ``mode`` stays ``shared``, yet nothing can be charged to it right
        # now, and the panel can offer the user's own key instead of an error.
        # Anything that would spend the key keeps failing closed.
        "shared_key_available": True,
        "shared_key_unavailable_reason": None,
        # A free model (OpenRouter's ``:free``) isn't held to the shared key's
        # monthly limit, and the host may relax its own limits for it.
        "free_model": is_free_credential(credential),
    }
    # A free shared model isn't capped, so its balance isn't read at all: it
    # stays null, and a meter that is down doesn't stop it.
    if credential and credential.mode == "shared" and not body["free_model"]:
        try:
            body["remaining_tokens"] = remaining_tokens(owner_id)
        except LLMError:
            # The failed meter read may leave the session needing a rollback
            # before the dataset lookup below.
            try:
                db.session.rollback()
            except Exception:
                current_app.logger.exception("rollback after a failed meter read failed")
            body["shared_key_available"] = False
            body["shared_key_unavailable_reason"] = METER_DOWN_MESSAGE

    dataset_id = request.args.get("dataset_id")
    if dataset_id:
        dataset = _dataset(dataset_id)
        body["acknowledged"] = bool(
            credential
            and acknowledgement(owner_id, acknowledgement_scope(dataset), credential.destination)
        )
    return jsonify(body), 200


@llm_bp.route("/key", methods=["PUT"])
@jwt_required()
def save_key():
    data = _body()
    api_key = data.get("api_key")
    base_url = data.get("base_url")
    model = data.get("model")
    for value in (api_key, base_url, model):
        if not isinstance(value, str) or not value.strip():
            raise ApiError(400, "api_key, base_url and model are required.", code="invalid_request")
    if len(base_url) > 500 or len(model) > 255:
        raise ApiError(400, "base_url or model is too long.", code="invalid_request")

    base_url = base_url.strip().rstrip("/")
    api_key = api_key.strip()
    model = model.strip()
    # As PATCH does: no NUL or lone surrogate, which no database can store.
    if not _storable_text(model, 255):
        raise ApiError(400, "The model name has characters it can't contain.", code="invalid_request")
    # The key's characters and the URL first, so neither can fail the encryption
    # or reach the provider; then the encryption, so a deployment without an
    # encryption key fails before the provider is asked.
    if not API_KEY_PATTERN.fullmatch(api_key):
        raise ApiError(400, BAD_KEY, code="invalid_request")
    _check_base_url(base_url)
    encrypted = encrypt_key(api_key)
    _check_with_provider(base_url, api_key, model)

    owner_id = _owner()
    row = LLMCredential.query.filter_by(owner_id=owner_id).first()
    if row is None:
        row = LLMCredential(owner_id=owner_id)
        db.session.add(row)
    row.encrypted_key = encrypted
    row.base_url = base_url
    row.model = model
    db.session.commit()
    # The key itself is never returned.
    return jsonify({"base_url": row.base_url, "model": row.model}), 200


@llm_bp.route("/key", methods=["PATCH"])
@jwt_required()
def change_key_model():
    """Change only the saved key's model, once the provider lists it; the key is
    never returned."""
    data = _strict_object_body()
    model = data.get("model") if data is not None else None
    trimmed = model.strip() if isinstance(model, str) else ""
    if data is None or set(data) != {"model"} or not _storable_text(trimmed, 255):
        raise ApiError(
            400,
            "Send only model, a non-empty string of at most 255 characters.",
            code="invalid_request",
        )
    owner_id = _owner()
    row = LLMCredential.query.filter_by(owner_id=owner_id).first()
    if row is None:
        raise ApiError(404, "There is no saved API key.", code="no_saved_key")
    ciphertext = row.encrypted_key
    saved_url, saved_key = _saved_key(row)
    # The provider may take seconds to answer: no read transaction stays open
    # meanwhile.
    db.session.commit()
    _check_base_url(saved_url)
    _check_with_provider(saved_url, saved_key, trimmed)
    # Only the key that was checked takes the model: a PUT or DELETE from another
    # tab in between means 0 rows, answered as 409 or 404, not a 500.
    changed = LLMCredential.query.filter_by(
        owner_id=owner_id, encrypted_key=ciphertext, base_url=saved_url
    ).update({"model": trimmed}, synchronize_session=False)
    still_saved = changed or LLMCredential.query.filter_by(owner_id=owner_id).count() > 0
    db.session.commit()
    if not changed and still_saved:
        raise ApiError(
            409,
            "Your key changed while the model was being checked. Choose the model again.",
            code="key_changed",
        )
    if not changed:
        raise ApiError(404, "There is no saved API key.", code="no_saved_key")
    return jsonify({"base_url": saved_url, "model": trimmed}), 200


def _check_with_provider(base_url, api_key, model):
    """Refuse a key the provider rejects, or a model it doesn't list (BAIGLE #240).

    A provider that can't be asked, because it doesn't list its models or
    doesn't answer, is no refusal: the key is saved unchecked. Neither the key
    nor the provider's answer is logged, and refusals are raised outside
    ``except`` blocks, as in ``list_models``.
    """
    refusal = None
    try:
        models = list_chat_models(base_url, api_key)
    except ModelListError as exc:
        refusal = exc.code
    host = urlsplit(base_url).hostname
    if refusal is not None:
        current_app.logger.info("key check for %s: %s", host, refusal)
        if refusal == "key_rejected":
            raise ApiError(400, LISTING_MESSAGES["key_rejected"], code="key_rejected")
        return
    listed = {entry["id"] for entry in models}
    # No chat model listed says nothing about this one: saved unchecked, as the
    # Settings form does.
    if listed and model not in listed:
        current_app.logger.info("key check for %s: model_unknown", host)
        raise ApiError(
            400,
            f'The provider doesn\'t offer a model called "{model}". Choose one from its list.',
            code="model_unknown",
        )


def _saved_key(row):
    """``(base_url, api_key)`` of a saved key, or ``saved_key_unreadable``."""
    unreadable = None
    try:
        api_key = decrypt_key(row.encrypted_key)
    except CredentialError as exc:
        unreadable = str(exc)
    if unreadable is None and not API_KEY_PATTERN.fullmatch(api_key):
        unreadable = LISTING_MESSAGES["saved_key_unreadable"]
    if unreadable is not None:
        raise ApiError(400, unreadable, code="saved_key_unreadable")
    return row.base_url, api_key


def _strict_object_body():
    """The JSON object sent, or None if the body isn't one or repeats a key.

    ``request.get_json`` keeps the last of two same-named members, so a body
    ``{"model": 1, "model": "x"}`` would pass a check of the first one's type.
    """

    def no_repeats(pairs):
        keys = [key for key, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ValueError("repeated member")
        return dict(pairs)

    if not request.is_json:  # as get_json would: a JSON body sent as text/plain isn't one
        return None
    try:
        data = json.loads(request.get_data(as_text=False) or b"null", object_pairs_hook=no_repeats)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _storable_text(value, limit):
    """Non-empty, at most ``limit`` characters, with no NUL (Postgres refuses it), and
    encodable as UTF-8 (no lone surrogates)."""
    if not value or len(value) > limit or "\x00" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


# Printable ASCII with no spaces: anything else can't go in a header as typed.
API_KEY_PATTERN = re.compile(r"[!-~]{1,512}")
BASE_URL_PATTERN = re.compile(r"[!-~]+")
BAD_KEY = "The API key has characters an API key can't contain."
PLAIN_HTTPS = "The base URL must be a plain https URL."


def _models_request(data):
    """``(base_url, api_key)`` from ``{base_url, api_key}`` or ``{use_saved_key: true}``."""
    if data.get("use_saved_key") is True and set(data) == {"use_saved_key"}:
        row = LLMCredential.query.filter_by(owner_id=_owner()).first()
        if row is None:
            raise ApiError(400, "There is no saved API key.", code="no_saved_key")
        return _saved_key(row)

    api_key = data.get("api_key")
    base_url = data.get("base_url")
    if (
        set(data) != {"api_key", "base_url"}
        or not isinstance(api_key, str)
        or not api_key.strip()
        or not isinstance(base_url, str)
        or not base_url.strip()
    ):
        raise ApiError(
            400,
            "Send base_url and api_key, or use_saved_key: true.",
            code="invalid_request",
        )
    if len(base_url) > 500:
        raise ApiError(400, "base_url is too long.", code="invalid_request")
    api_key = api_key.strip()
    if not API_KEY_PATTERN.fullmatch(api_key):
        raise ApiError(400, BAD_KEY, code="invalid_request")
    return base_url.strip().rstrip("/"), api_key


def _check_base_url(base_url):
    """``base_url_refused`` unless it is a plain public https URL with no query."""
    refused = None
    if not BASE_URL_PATTERN.fullmatch(base_url):
        refused = PLAIN_HTTPS
    elif "?" in base_url or "#" in base_url:
        refused = "The base URL can't have a query or fragment."
    else:
        try:
            urlsplit(base_url).port  # a bad port or IPv6 literal raises here
            validate_byok_url(base_url)
        except CredentialError as exc:
            refused = str(exc)
        except ValueError:
            refused = PLAIN_HTTPS
    if refused is not None:
        raise ApiError(400, refused, code="base_url_refused")


@llm_bp.route("/models", methods=["POST"])
@jwt_required()
def list_models():
    """The chat models a provider offers, to check a key or pick a model id.

    The key sent here is never stored. Rate limiting is the host's policy.
    Refusals are raised outside ``except`` blocks, so none carries a library
    exception, which can hold the request headers, as its context.
    """
    base_url, api_key = _models_request(_body())
    _check_base_url(base_url)
    refusal = None
    try:
        models = list_chat_models(base_url, api_key)
    except ModelListError as exc:
        refusal = exc
    if refusal is not None:
        # Neither the key nor the provider's answer is logged, only the outcome.
        current_app.logger.info(
            "model listing refused for %s: %s", urlsplit(base_url).hostname, refusal.code
        )
        status = 502 if refusal.code == "provider_unreachable" else 400
        raise ApiError(status, str(refusal), code=refusal.code)
    return jsonify({"models": models}), 200


@llm_bp.route("/key", methods=["DELETE"])
@jwt_required()
def delete_key():
    LLMCredential.query.filter_by(owner_id=_owner()).delete()
    db.session.commit()
    return jsonify({"deleted": True}), 200


@llm_bp.route("/datasets/<dataset_id>/acknowledgement", methods=["POST"])
@jwt_required()
def acknowledge(dataset_id):
    dataset = _dataset(dataset_id)
    credential = _credential()
    # The client must name what the user saw, so a changed destination can't be
    # acknowledged by a stale screen.
    if _body().get("destination") != credential.destination:
        raise ApiError(
            409,
            "The LLM destination has changed. Please review it again.",
            code="destination_changed",
            destination=credential.destination,
        )

    owner_id = _owner()
    scope_id = acknowledgement_scope(dataset)
    row = acknowledgement(owner_id, scope_id, credential.destination)
    if row is None:
        row = LLMAcknowledgement(
            owner_id=owner_id, scope_id=scope_id, destination=credential.destination
        )
        db.session.add(row)
        db.session.commit()
        audit = current_app.config.get("LLM_AUDIT_HOOK")
        if audit is not None:
            audit(
                "llm_acknowledged",
                owner_id,
                scope_id=scope_id,
                destination=credential.destination,
            )
    return jsonify(row.to_dict()), 200


@llm_bp.route("/datasets/<dataset_id>/prompt", methods=["GET"])
@jwt_required()
def get_prompt(dataset_id):
    dataset = _dataset(dataset_id)
    version, template, definitions = current_prompt(dataset)
    return (
        jsonify({"version": version, "template": template, "definitions": definitions}),
        200,
    )


@llm_bp.route("/datasets/<dataset_id>/prompt", methods=["PUT"])
@jwt_required()
def update_prompt(dataset_id):
    dataset = _labelable_dataset(dataset_id)
    data = _body()
    template = data.get("template")
    definitions = data.get("definitions", {})
    try:
        check_template(template, definitions, dataset.labels)
    except PromptRejected as exc:
        raise ApiError(400, str(exc), code="prompt_rejected")

    credential = _ready_credential(dataset)
    verdict = call_metered(
        credential, _owner(), scope_messages(template, definitions, dataset.labels)
    )
    try:
        parse_scope_verdict(verdict)
    except PromptRejected as exc:
        raise ApiError(400, str(exc), code="prompt_rejected")

    version = current_prompt(dataset)[0] + 1
    row = LLMPrompt(
        dataset_id=dataset.id, version=version, template=template, definitions=definitions
    )
    db.session.add(row)
    db.session.commit()
    return jsonify(row.to_dict()), 200


@llm_bp.route("/datasets/<dataset_id>/suggestions", methods=["POST"])
@jwt_required()
def create_suggestions(dataset_id):
    """Suggestions for a current batch, generated while the user waits."""
    dataset = _labelable_dataset(dataset_id)
    task_ids = _body().get("task_ids")
    if not task_ids:
        raise ApiError(400, "task_ids is required.")
    limit = int_setting("LLM_MAX_SYNC_TASKS")
    if not isinstance(task_ids, list) or len(task_ids) > limit:
        raise ApiError(400, f"Send at most {limit} task ids. Use annotate for more.")

    credential = _ready_credential(dataset)
    result = suggest_tasks(dataset, _pending_tasks(dataset, task_ids), credential, _owner())
    return (
        jsonify(
            {
                "suggestions": [s.to_dict() for s in result["created"]],
                "skipped": result["skipped"],
                "invalid": result["invalid"],
            }
        ),
        200,
    )


@llm_bp.route("/datasets/<dataset_id>/suggestions", methods=["GET"])
@jwt_required()
def list_suggestions(dataset_id):
    dataset = _dataset(dataset_id)
    query = LLMSuggestion.query.join(AnnotationTask).filter(
        AnnotationTask.dataset_id == dataset.id, AnnotationTask.is_holdout.is_(False)
    )
    status_filter = request.args.get("status")
    if status_filter:
        query = query.filter(LLMSuggestion.status == status_filter)
    suggestions = query.order_by(LLMSuggestion.created_at).all()
    return jsonify({"suggestions": [s.to_dict() for s in suggestions]}), 200


def _owned_suggestion(suggestion_id):
    suggestion = (
        LLMSuggestion.query.join(AnnotationTask)
        .join(Dataset)
        .filter(LLMSuggestion.id == suggestion_id, Dataset.owner_id == _owner())
        .first()
    )
    if suggestion is None:
        raise ApiError(404, "Suggestion not found")
    return suggestion


@llm_bp.route("/suggestions/<suggestion_id>/confirm", methods=["POST"])
@jwt_required()
def confirm_suggestion(suggestion_id):
    """Accept a suggestion, or pass ``label`` to correct it."""
    suggestion = _owned_suggestion(suggestion_id)
    task = suggestion.task
    if task.is_holdout:
        raise ApiError(409, "This text instance is held back to check the Model, so it can't take a suggestion.")
    label = _body().get("label", suggestion.label)
    if label not in (task.dataset.labels or []):
        raise ApiError(400, "That label isn't one of this dataset's labels.")

    corrected = label != suggestion.label
    suggestion.status = "corrected" if corrected else "accepted"
    task.annotation_label = label
    # The suggestion's label replaces any Assignment; it is rebuilt from the label.
    task.annotation_payload = None
    task.status = "annotated"
    task.label_source = "human" if corrected else "llm_confirmed"
    task.updated_at = datetime.utcnow()
    db.session.commit()
    return jsonify({"suggestion": suggestion.to_dict(), "task": task.to_dict()}), 200


@llm_bp.route("/suggestions/<suggestion_id>/reject", methods=["POST"])
@jwt_required()
def reject_suggestion(suggestion_id):
    suggestion = _owned_suggestion(suggestion_id)
    suggestion.status = "rejected"
    db.session.commit()
    return jsonify({"suggestion": suggestion.to_dict()}), 200


def _agreement(dataset):
    """How often the latest model and prompt matched human decisions.

    A new model or prompt starts at zero, so bulk accept can only ever rest on
    evidence about the suggestions it would accept.
    """
    latest = (
        LLMSuggestion.query.join(AnnotationTask)
        .filter(AnnotationTask.dataset_id == dataset.id)
        .order_by(LLMSuggestion.created_at.desc())
        .first()
    )
    min_sample = int_setting("LLM_AGREEMENT_MIN_SAMPLE")
    threshold = float_setting("LLM_AGREEMENT_THRESHOLD")
    # ``checked`` and ``checkable`` count from the same text instances: this
    # Dataset's, held-back ones left out (the holdout is drawn from text
    # instances no LLM touched, so none of them is ever checked).
    base = (
        AnnotationTask.dataset_id == dataset.id,
        AnnotationTask.is_holdout.is_(False),
    )
    # How many could still add to ``checked``: the pending ones Try it can ask
    # the AI about. A skipped one isn't served again, so isn't counted.
    checkable = (
        select(func.count(AnnotationTask.id))
        .where(*base, AnnotationTask.status == "pending")
        .scalar_subquery()
    )
    result = {
        "model": latest.model if latest else None,
        "prompt_version": latest.prompt_version if latest else None,
        "checked": 0,
        "checkable": 0,
        "agreed": 0,
        "rate": None,
        "min_sample": min_sample,
        "threshold": threshold,
        "unlocked": False,
    }
    if latest is None:
        result["checkable"] = db.session.query(checkable).scalar()
        return result

    def confirmed(*extra):
        return (
            select(func.count(LLMSuggestion.id))
            .join(AnnotationTask, LLMSuggestion.task_id == AnnotationTask.id)
            .where(
                *base,
                AnnotationTask.status == "annotated",
                AnnotationTask.label_source.in_(CONFIRMED_SOURCES),
                LLMSuggestion.model == latest.model,
                LLMSuggestion.prompt_version == latest.prompt_version,
                *extra,
            )
            .scalar_subquery()
        )

    # One statement, so one snapshot: a confirmation committing between two
    # reads would count the same text instance as both checked and checkable.
    result["checkable"], checked, agreed = db.session.query(
        checkable,
        confirmed(),
        confirmed(LLMSuggestion.label == AnnotationTask.annotation_label),
    ).one()
    result["checked"] = checked
    result["agreed"] = agreed
    if checked:
        result["rate"] = round(agreed / checked, 4)
        result["unlocked"] = checked >= min_sample and result["rate"] >= threshold
    return result


@llm_bp.route("/datasets/<dataset_id>/agreement", methods=["GET"])
@jwt_required()
def agreement(dataset_id):
    return jsonify(_agreement(_dataset(dataset_id))), 200


@llm_bp.route("/datasets/<dataset_id>/bulk-accept", methods=["POST"])
@jwt_required()
def bulk_accept(dataset_id):
    dataset = _dataset(dataset_id)
    check = _agreement(dataset)
    if not check["unlocked"]:
        raise ApiError(
            403,
            f"Bulk accept needs {check['min_sample']} checked text "
            f"instance{'' if check['min_sample'] == 1 else 's'} at "
            f"{check['threshold']:.0%} agreement.",
            code="agreement_not_met",
            agreement=check,
        )

    suggestions = (
        LLMSuggestion.query.join(AnnotationTask)
        .filter(
            AnnotationTask.dataset_id == dataset.id,
            AnnotationTask.status == "pending",
            AnnotationTask.is_holdout.is_(False),
            LLMSuggestion.status == "pending",
            LLMSuggestion.model == check["model"],
            LLMSuggestion.prompt_version == check["prompt_version"],
            # A suggestion for a label the Dataset no longer names (removed with
            # PUT /datasets/<id>/label-set) is never written as a label.
            LLMSuggestion.label.in_(dataset.labels or []),
        )
        .all()
    )
    now = datetime.utcnow()
    for suggestion in suggestions:
        suggestion.status = "bulk_accepted"
        suggestion.bulk_agreement = check
        task = suggestion.task
        task.annotation_label = suggestion.label
        task.status = "annotated"
        task.label_source = "llm_bulk"
        task.updated_at = now
    db.session.commit()
    return jsonify({"accepted": len(suggestions), "agreement": check}), 200


JOB_RUNNING_MESSAGE = (
    "A labelling job is already running for you. Wait for it to finish, then start another."
)


def refuse_if_job_running(redis_client, owner_id, job_id, total):
    """Queue this job's status as the owner's one active job, or refuse with 409.

    The LLM worker runs one job at a time and a job may wait out a provider's
    limit, so one owner's jobs queued back to back would hold up everyone's.
    """
    active = claim_llm_job(redis_client, owner_id, job_id, total)
    if active is not None:
        raise ApiError(409, JOB_RUNNING_MESSAGE, code="job_running", job_id=active)


def drop_claimed_job(redis_client, owner_id, job_id):
    """A claimed job that never reached the queue: free the owner, best effort."""
    try:
        release_llm_job(redis_client, owner_id, job_id)
        redis_client.delete(llm_job_status_key(job_id))
    except Exception:
        logger.warning("Could not free LLM job %s after a failed enqueue", job_id, exc_info=True)


def _shared_remaining(credential, free):
    """Tokens left on the shared key, or None. A free model's balance isn't read."""
    if credential.mode != "shared" or free:
        return None
    return remaining_tokens(_owner())


def _estimate(dataset, credential, task_ids, provider_allowance=True):
    """The job's size and cost. ``over_provider_limit`` only warns: nothing refuses on it.

    ``provider_allowance`` False skips asking the provider for a free model's
    daily allowance (the seed only needs ``within_budget``, and Start follows
    the estimate the user already saw); the provider fields are then null and
    ``over_provider_limit`` false.
    """
    tasks = _pending_tasks(dataset, task_ids)
    estimated = estimate_job_tokens(dataset, tasks)
    free = is_free_credential(credential)
    remaining = _shared_remaining(credential, free)
    daily_limit = daily_remaining = None
    if free and provider_allowance:
        daily_limit, daily_remaining = openrouter_free_allowance(
            credential.base_url, credential.api_key
        )
    over = False
    if free and provider_allowance:
        # Warn-only: by what is left today, else the allowance, else the lower
        # allowance (50) when the provider didn't say which applies.
        if daily_remaining is not None:
            over = len(tasks) > daily_remaining
        elif daily_limit is not None:
            over = len(tasks) > daily_limit
        else:
            over = len(tasks) > FREE_TIER_DAILY_REQUESTS
    return tasks, {
        "tasks": len(tasks),
        "estimated_tokens": estimated,
        "remaining_tokens": remaining,
        "within_budget": free or remaining is None or estimated <= remaining,
        "destination": credential.destination,
        "free_model": free,
        "provider_daily_limit": daily_limit,
        "provider_daily_remaining": daily_remaining,
        # The shared key's allowance is the platform's, shared by every user.
        "provider_allowance_shared": credential.mode == "shared",
        "over_provider_limit": over,
    }


@llm_bp.route("/datasets/<dataset_id>/annotate/estimate", methods=["POST"])
@jwt_required()
def estimate_annotation(dataset_id):
    dataset = _labelable_dataset(dataset_id)
    credential = _credential()
    return jsonify(_estimate(dataset, credential, _body().get("task_ids"))[1]), 200


QUEUE_CHANGED_MESSAGE = (
    "The text instances still to label changed since the cost was worked out. Work it out again."
)


def _lock_pending_tasks(dataset):
    """FOR NO KEY UPDATE (Postgres; SQLite ignores it) on this Dataset's pending, not
    held-back text instances, held until the request's transaction ends.

    A rescore (``process_scoring_task``, the loop's shuffle and first-batch
    scores, ``reset_loops``) writes these rows' scores and commits, so it waits
    for Start's enqueue, and Start waits for a rescore already writing. Locked
    in id order, the order the ORM flushes updates in, so the two never
    deadlock. Nothing is read from this statement: after waiting, Postgres
    doesn't sort the rows again, so the queue order is read by a fresh
    statement afterwards, which sees a rescore that committed meanwhile.
    """
    (
        AnnotationTask.query.with_entities(AnnotationTask.id)
        .filter(*_pending_filters(dataset))
        .order_by(AnnotationTask.id)
        # FOR NO KEY UPDATE: still conflicts with the score and status UPDATEs
        # of a rescore or a label, but lets a suggestion's foreign-key INSERT
        # (the worker, Try it) go on.
        .with_for_update(key_share=True)
        .all()
    )


# The most a queue_count may name: a database LIMIT takes a 32-bit integer.
MAX_QUEUE_COUNT = 2**31 - 1


def _queue_scope(data):
    """The ids Start labels, and the queue prefix to check them against (BAIGLE #258).

    ``queue_prefix`` is the first pending, not held-back text instances in
    queue order as the estimate took them, and ``queue_count`` (optional, at
    least as long as the prefix) the N the user chose: fewer than N may have
    been pending. Returns ``(task_ids, prefix, count)``; without
    ``queue_prefix`` the request's ``task_ids`` are used as before and there is
    nothing to check. Only the request is read here: ``_check_queue_prefix``
    reads the queue, just before the enqueue.
    """
    prefix = data.get("queue_prefix")
    if prefix is None:
        return data.get("task_ids"), None, None
    if not isinstance(prefix, list) or not prefix:
        raise ApiError(400, "queue_prefix must be a non-empty list of task ids.")
    prefix = [str(task_id) for task_id in prefix]
    count = data.get("queue_count")
    if count is None:
        count = len(prefix)
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or not max(1, len(prefix)) <= count <= MAX_QUEUE_COUNT
    ):
        raise ApiError(
            400, "queue_count must be a whole number no smaller than queue_prefix's length."
        )
    task_ids = data.get("task_ids")
    if task_ids is None:
        return prefix, prefix, count
    if not isinstance(task_ids, list):
        raise ApiError(400, "task_ids must be a list.")
    in_prefix = set(prefix)
    if any(str(task_id) not in in_prefix for task_id in task_ids):
        raise ApiError(400, "task_ids must all be in queue_prefix.")
    return task_ids, prefix, count


def _check_queue_prefix(dataset, prefix, count):
    """Refuses with 409 ``queue_changed`` unless the first ``count`` text
    instances the queue serves are still exactly ``prefix``: a rescore since the
    estimate can put others first, or more may be pending.

    Called last before the enqueue, after the estimate and its usage meter (an
    HTTP call under some hosts), so the rows are locked only for the Redis
    calls that follow. They stay locked until the caller's transaction ends,
    after the enqueue: nothing between here and ``lpush`` commits.
    """
    _lock_pending_tasks(dataset)
    current = [str(task.id) for task in _pending_tasks(dataset, limit=count)]
    if current != prefix:
        raise ApiError(409, QUEUE_CHANGED_MESSAGE, code="queue_changed")


@llm_bp.route("/datasets/<dataset_id>/annotate", methods=["POST"])
@jwt_required()
def start_annotation(dataset_id):
    """Standalone annotation of a subset or a whole dataset, on the worker."""
    dataset = _labelable_dataset(dataset_id)
    data = _body()
    if data.get("confirm_estimate") is not True:
        raise ApiError(400, "Review the estimate, then send confirm_estimate: true.")

    credential = _ready_credential(dataset)
    task_ids, prefix, count = _queue_scope(data)
    # The user saw the provider's allowance in the estimate; Start doesn't ask again.
    tasks, estimate = _estimate(dataset, credential, task_ids, provider_allowance=False)
    if not tasks:
        # The estimate's text instances were labelled meanwhile: the queue moved
        # on, so a new estimate may still find some.
        if prefix is not None:
            _check_queue_prefix(dataset, prefix, count)
        raise ApiError(400, "There are no pending text instances to annotate.")
    if not estimate["within_budget"]:
        raise ApiError(
            429,
            "This job is larger than your remaining monthly limit.",
            code="budget_exhausted",
            byok_available=True,
            estimate=estimate,
        )

    if prefix is not None:
        # The text instances the estimate read are still the next ones, or a
        # refusal: checked last, with the rows locked until the enqueue.
        _check_queue_prefix(dataset, prefix, count)

    job_id = str(uuid.uuid4())
    owner_id = _owner()
    redis_client = current_app.redis_client
    refuse_if_job_running(redis_client, owner_id, job_id, len(tasks))
    try:
        if estimate["free_model"]:
            # Start uses up the free allowance; the next estimate reads it again.
            forget_openrouter_allowance(credential.base_url, credential.api_key)
        # ids are uuid.UUID on Postgres; the queue message is JSON.
        redis_client.lpush(
            "llm_queue",
            json.dumps(
                {
                    "job_id": job_id,
                    "dataset_id": str(dataset.id),
                    "owner_id": owner_id,
                    "mode": credential.mode,
                    # Where the user agreed the text may go; the worker sends
                    # nowhere else (BAIGLE #233).
                    "destination": credential.destination,
                    "host": credential.host,
                    "task_ids": [str(task.id) for task in tasks],
                }
            ),
        )
    except Exception:
        drop_claimed_job(redis_client, owner_id, job_id)
        raise
    return jsonify({"job_id": job_id, "estimate": estimate}), 202


@llm_bp.route("/jobs/<job_id>", methods=["GET"])
@jwt_required()
def job_status(job_id):
    raw = current_app.redis_client.get(llm_job_status_key(job_id))
    status_body = json.loads(raw) if raw else None
    if status_body is None or status_body.get("owner_id") != _owner():
        raise ApiError(404, "Job not found")
    status_body.pop("owner_id")
    status_body.pop("updated_at", None)  # the lock's liveness stamp, not the job's state
    return jsonify(status_body), 200
