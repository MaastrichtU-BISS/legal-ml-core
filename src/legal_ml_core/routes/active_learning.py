"""Active learning API: start a dataset's loop, read its state, retrain."""
import json
import logging
import uuid

from flask import Blueprint, current_app, jsonify, request

from ..active_learning.loop import (
    LoopError,
    llm_seed_sample,
    llm_seed_texts,
    loop_state,
    rename_label,
    request_retrain,
    request_verification,
    set_strategy,
    settings,
    start_loop,
)
from ..auth import get_jwt_identity, jwt_required
from ..db import db
from ..llm.models_list import forget_openrouter_allowance
from ..models import Dataset
from ..queue_contract import LLM_JOB_STATUS_TTL_SECONDS, llm_seed_job_key

active_learning_bp = Blueprint("active_learning", __name__)
logger = logging.getLogger(__name__)


def _owned_dataset(dataset_id):
    return Dataset.query.filter_by(id=dataset_id, owner_id=str(get_jwt_identity())).first()


def _not_found():
    return jsonify({"success": False, "error": "Dataset not found"}), 404


def _refused(error):
    db.session.rollback()
    return jsonify({"success": False, "error": error.message}), error.status


@active_learning_bp.route("/settings", methods=["GET"])
@jwt_required()
def get_settings():
    return jsonify({"success": True, **settings()}), 200


@active_learning_bp.route("/datasets/<dataset_id>", methods=["GET"])
@jwt_required()
def get_state(dataset_id):
    dataset = _owned_dataset(dataset_id)
    if not dataset:
        return _not_found()
    return jsonify({"success": True, **loop_state(dataset)}), 200


@active_learning_bp.route("/datasets/<dataset_id>/start", methods=["POST"])
@jwt_required()
def start(dataset_id):
    from .llm import ApiError

    dataset = _owned_dataset(dataset_id)
    if not dataset:
        return _not_found()
    options = request.get_json(silent=True) or {}
    try:
        credential = _llm_seed_credential(dataset, options) if options.get("seed_source") == "llm" else None
        start_loop(dataset, options)
        seed_job = _llm_seed_job(dataset, credential) if credential else None
    except LoopError as error:
        return _refused(error)
    except ApiError as error:
        db.session.rollback()
        return jsonify({"success": False, **error.body}), error.status
    try:
        db.session.commit()
    except Exception:
        if seed_job:
            _drop_llm_seed(seed_job)
        raise
    if seed_job:
        _queue_llm_seed(dataset, seed_job)
    return jsonify({"success": True, **loop_state(dataset)}), 201


@active_learning_bp.route("/datasets/<dataset_id>/seed-estimate", methods=["POST"])
@jwt_required()
def seed_estimate(dataset_id):
    """What an LLM-suggested first batch would send and cost, before starting."""
    from types import SimpleNamespace

    from ..llm.suggest import estimate_job_tokens, is_free_credential
    from .llm import ApiError, _credential, _labelable_dataset, _shared_remaining

    dataset = _owned_dataset(dataset_id)
    if not dataset:
        return _not_found()
    try:
        _labelable_dataset(dataset.id)
        credential = _credential()
        texts = llm_seed_texts(dataset, request.get_json(silent=True) or {})
    except LoopError as error:
        return _refused(error)
    except ApiError as error:
        return jsonify({"success": False, **error.body}), error.status
    estimated = estimate_job_tokens(dataset, [SimpleNamespace(text=text) for text in texts])
    free = is_free_credential(credential)
    remaining = _shared_remaining(credential, free)
    return jsonify(
        {
            "tasks": len(texts),
            "estimated_tokens": estimated,
            "remaining_tokens": remaining,
            # A free shared model is metered but not held to the monthly limit.
            "within_budget": free or remaining is None or estimated <= remaining,
            "destination": credential.destination,
        }
    ), 200


def _llm_seed_credential(dataset, options):
    """Everything an LLM seed needs, checked before the loop starts."""
    from .llm import ApiError, _labelable_dataset, _ready_credential

    if options.get("confirm_estimate") is not True:
        raise ApiError(400, "Review the estimate, then send confirm_estimate: true.")
    _labelable_dataset(dataset.id)
    return _ready_credential(dataset)


def _llm_seed_job(dataset, credential):
    """The worker message for the seed, refused when over the monthly limit."""
    from .llm import ApiError, _estimate, refuse_if_job_running

    # start_loop adds the config without the dataset seeing it yet.
    db.session.flush()
    db.session.refresh(dataset)
    # Only within_budget is used here, so the provider isn't asked for its allowance.
    tasks, estimate = _estimate(
        dataset,
        credential,
        [task.id for task in llm_seed_sample(dataset)],
        provider_allowance=False,
    )
    if not estimate["within_budget"]:
        raise ApiError(
            429,
            "Choosing the first batch is larger than your remaining monthly limit.",
            code="budget_exhausted",
            byok_available=True,
            estimate=estimate,
        )
    # ids are uuid.UUID on Postgres; the queue message is JSON.
    job = {
        "job_id": str(uuid.uuid4()),
        "dataset_id": str(dataset.id),
        "owner_id": str(get_jwt_identity()),
        "mode": credential.mode,
        # Where the user agreed the text may go (BAIGLE #233).
        "destination": credential.destination,
        "host": credential.host,
        "task_ids": [str(task.id) for task in tasks],
        "seed_batch_size": dataset.al_config.batch_size,
    }
    # One LLM job per owner on the shared worker; last, so a refusal above claims nothing.
    refuse_if_job_running(current_app.redis_client, job["owner_id"], job["job_id"], len(tasks))
    if estimate["free_model"]:
        # The seed uses up the free allowance; the next estimate reads it again.
        forget_openrouter_allowance(credential.base_url, credential.api_key)
    return job


def _drop_llm_seed(job):
    """The claimed seed job never reaches the queue, so free the owner."""
    from .llm import drop_claimed_job

    drop_claimed_job(current_app.redis_client, job["owner_id"], job["job_id"])


def _queue_llm_seed(dataset, job):
    redis_client = current_app.redis_client
    seed_key = llm_seed_job_key(dataset.id)
    try:
        redis_client.setex(seed_key, LLM_JOB_STATUS_TTL_SECONDS, job["job_id"])
        redis_client.lpush("llm_queue", json.dumps(job))
    except Exception:
        _drop_llm_seed(job)
        try:
            if redis_client.get(seed_key) == job["job_id"]:
                redis_client.delete(seed_key)
        except Exception:
            logger.warning("Could not clear the seed job of dataset %s", dataset.id, exc_info=True)
        raise


@active_learning_bp.route("/datasets/<dataset_id>/strategy", methods=["PUT"])
@jwt_required()
def change_strategy(dataset_id):
    dataset = _owned_dataset(dataset_id)
    if not dataset:
        return _not_found()
    try:
        set_strategy(dataset, (request.get_json(silent=True) or {}).get("strategy"))
    except LoopError as error:
        return _refused(error)
    db.session.commit()
    return jsonify({"success": True, **loop_state(dataset)}), 200


@active_learning_bp.route("/datasets/<dataset_id>/labels", methods=["PUT"])
@jwt_required()
def correct_label(dataset_id):
    dataset = _owned_dataset(dataset_id)
    if not dataset:
        return _not_found()
    body = request.get_json(silent=True) or {}
    try:
        rename_label(dataset, body.get("from"), body.get("to"))
    except LoopError as error:
        return _refused(error)
    db.session.commit()
    return jsonify({"success": True, **loop_state(dataset)}), 200


@active_learning_bp.route("/datasets/<dataset_id>/retrain", methods=["POST"])
@jwt_required()
def retrain(dataset_id):
    dataset = _owned_dataset(dataset_id)
    if not dataset:
        return _not_found()
    try:
        body, status = request_retrain(dataset, str(get_jwt_identity()))
    except LoopError as error:
        return _refused(error)
    return jsonify({"success": status < 400, **body}), status


@active_learning_bp.route("/datasets/<dataset_id>/verify", methods=["POST"])
@jwt_required()
def verify(dataset_id):
    dataset = _owned_dataset(dataset_id)
    if not dataset:
        return _not_found()
    try:
        request_verification(dataset)
    except LoopError as error:
        return _refused(error)
    return jsonify({"success": True, "message": "Checking the score"}), 202
