"""A Model can cap how many text instances a training run uses (BAIGLE #250):
`parameters.max_text_instances`, picked at random with the run's seed."""
import json

import pandas as pd
import pytest

from legal_ml_core import Dataset, Model, TrainingJob, db
from legal_ml_core.annotation_queue import create_annotation_tasks
from legal_ml_core.compute.tasks import process_training_task
from legal_ml_core.compute.trainer import MLModelTrainer
from legal_ml_core.routes.models import parameter_refusal
from tests.conftest import TEST_USER_ID

LABEL = "Text instances to train on"


@pytest.mark.parametrize(
    "value, error",
    [
        ("20", f"{LABEL} must be a whole number."),
        (True, f"{LABEL} must be a whole number."),
        (20.0, f"{LABEL} must be a whole number."),
        (9, f"{LABEL} must be between 10 and 1000000."),
        (1_000_001, f"{LABEL} must be between 10 and 1000000."),
    ],
)
def test_a_cap_that_is_not_a_whole_number_in_range_is_refused(value, error):
    assert parameter_refusal("naive_bayes", {"max_text_instances": value}) == {
        "error": error,
        "field": "max_text_instances",
    }


@pytest.mark.parametrize("value", [None, 10, 500, 1_000_000])
def test_no_cap_or_a_whole_number_in_range_is_accepted(value):
    assert parameter_refusal("naive_bayes", {"max_text_instances": value}) is None


class RecordingTrainer(MLModelTrainer):
    """The real trainer, noting what each training call was given."""

    seen = {}

    def train_classification_model(self, texts, labels, model_type, parameters):
        RecordingTrainer.seen["texts"] = list(texts)
        RecordingTrainer.seen["parameters"] = dict(parameters)
        return super().train_classification_model(texts, labels, model_type, parameters)

    def train_token_classification(self, examples, model_type, parameters):
        RecordingTrainer.seen["examples"] = list(examples)
        raise RuntimeError("recorded")

    def train_seq2seq(self, examples, model_type, parameters):
        RecordingTrainer.seen["examples"] = list(examples)
        raise RuntimeError("recorded")


def _dataset(app, path, rows, task_type, columns=()):
    with app.app_context():
        dataset = Dataset(
            owner_id=TEST_USER_ID,
            name="D1",
            file_path=str(path),
            row_count=rows,
            columns=list(columns),
            task_type=task_type,
        )
        db.session.add(dataset)
        db.session.commit()
        return dataset.id


def _classifying(app, tmp_path, rows=30):
    path = tmp_path / "train.csv"
    pd.DataFrame(
        {"text": [f"document number {n} about case {n}" for n in range(rows)], "label": ["civil", "criminal"] * (rows // 2)}
    ).to_csv(path, index=False)
    return _dataset(app, path, rows, "classification")


def _run(app, fake_redis, dataset_id, model_type, task_type, parameters):
    RecordingTrainer.seen = {}
    with app.app_context():
        dataset = db.session.get(Dataset, dataset_id)
        model = Model(
            owner_id=TEST_USER_ID,
            dataset_id=dataset_id,
            name="M",
            model_type=model_type,
            parameters=parameters,
            status="training",
        )
        db.session.add(model)
        db.session.flush()
        job = TrainingJob(owner_id=TEST_USER_ID, model_id=model.id, status="pending")
        db.session.add(job)
        db.session.commit()
        process_training_task(
            {
                "job_id": job.id,
                "model_id": model.id,
                "dataset_id": dataset_id,
                "model_type": model_type,
                "parameters": parameters,
                "dataset_path": dataset.file_path,
                "task_type": task_type,
                "preprocessing_options": {},
            },
            fake_redis,
            app.config["MODEL_FOLDER"],
            trainer_factory=RecordingTrainer,
        )
        return db.session.get(TrainingJob, job.id), dict(RecordingTrainer.seen)


def _numbers(texts):
    return [int(text.split()[2]) for text in texts]


def test_a_capped_run_trains_on_that_many_text_instances_in_dataset_order(app, fake_redis, tmp_path):
    dataset_id = _classifying(app, tmp_path)

    job, seen = _run(app, fake_redis, dataset_id, "naive_bayes", "classification", {"max_text_instances": 12})

    assert job.status == "completed", job.error_message
    numbers = _numbers(seen["texts"])
    assert len(numbers) == 12
    assert numbers == sorted(numbers)
    assert job.metrics["text_instances_used"] == 12
    assert job.metrics["text_instances_left_out"] == 18


def test_the_same_settings_pick_the_same_text_instances(app, fake_redis, tmp_path):
    dataset_id = _classifying(app, tmp_path)

    _, first = _run(app, fake_redis, dataset_id, "naive_bayes", "classification", {"max_text_instances": 12})
    _, again = _run(app, fake_redis, dataset_id, "naive_bayes", "classification", {"max_text_instances": 12})
    _, other_seed = _run(
        app, fake_redis, dataset_id, "naive_bayes", "classification", {"max_text_instances": 12, "random_state": 7}
    )

    assert first["texts"] == again["texts"]
    assert first["texts"] != other_seed["texts"]


@pytest.mark.parametrize("parameters", [{}, {"max_text_instances": None}, {"max_text_instances": 1000}])
def test_no_cap_or_a_cap_above_the_dataset_size_uses_every_text_instance(app, fake_redis, tmp_path, parameters):
    dataset_id = _classifying(app, tmp_path)

    job, seen = _run(app, fake_redis, dataset_id, "naive_bayes", "classification", parameters)

    assert job.status == "completed", job.error_message
    assert _numbers(seen["texts"]) == list(range(30))
    assert job.metrics["text_instances_used"] == 30
    assert job.metrics["text_instances_left_out"] == 0


def test_a_span_task_trains_on_at_most_the_cap(app, fake_redis, tmp_path):
    texts = [f"Case {n}: John Smith works for Acme Corp." for n in range(15)]
    spans = [
        json.dumps([{"text": "John Smith", "start": t.find("John"), "end": t.find("John") + 10, "type": "PERSON"}])
        for t in texts
    ]
    path = tmp_path / "ner.csv"
    pd.DataFrame({"text": texts, "entities": spans}).to_csv(path, index=False)
    dataset_id = _dataset(app, path, len(texts), "ner")
    with app.app_context():
        create_annotation_tasks(db.session.get(Dataset, dataset_id))
        db.session.commit()

    _, seen = _run(app, fake_redis, dataset_id, "distilbert_ner", "ner", {"max_text_instances": 10})
    _, again = _run(app, fake_redis, dataset_id, "distilbert_ner", "ner", {"max_text_instances": 10})

    assert len(seen["examples"]) == 10
    assert seen["examples"] == again["examples"]
    picked = [int(example[0].split()[1].rstrip(":")) for example in seen["examples"]]
    assert picked == sorted(picked)


def test_a_summarization_task_trains_on_at_most_the_cap(app, fake_redis, tmp_path):
    path = tmp_path / "sums.csv"
    rows = [(f"The court decided case {n}.", f"Case {n}.") for n in range(15)]
    pd.DataFrame({"text": [t for t, _ in rows], "summary": [s for _, s in rows]}).to_csv(path, index=False)
    dataset_id = _dataset(
        app, path, len(rows), "summarization", columns=[{"name": "text"}, {"name": "summary"}]
    )

    _, seen = _run(app, fake_redis, dataset_id, "t5_small", "summarization", {"max_text_instances": 10})

    assert len(seen["examples"]) == 10
    assert set(seen["examples"]) <= set(rows)
    assert seen["examples"] == [row for row in rows if row in seen["examples"]]


def test_the_cap_survives_create_and_start_and_is_not_a_hyperparameter(
    client, auth_headers, app, fake_redis, tmp_path
):
    dataset_id = _classifying(app, tmp_path)

    created = client.post(
        "/api/models/",
        json={"name": "M", "dataset_id": dataset_id, "model_type": "naive_bayes", "parameters": {"max_text_instances": 12}},
        headers=auth_headers,
    )
    assert created.status_code == 201, created.get_json()
    model = created.get_json()["model"]
    assert model["parameters"]["max_text_instances"] == 12

    updated = client.put(
        f"/api/models/{model['id']}",
        json={"parameters": {"max_text_instances": 14}},
        headers=auth_headers,
    )
    assert updated.status_code == 200, updated.get_json()

    refused = client.put(
        f"/api/models/{model['id']}",
        json={"parameters": {"max_text_instances": 5}},
        headers=auth_headers,
    )
    assert refused.status_code == 400
    assert refused.get_json()["field"] == "max_text_instances"

    started = client.post(f"/api/models/{model['id']}/train", json={}, headers=auth_headers)
    assert started.status_code == 200, started.get_json()
    task = json.loads(fake_redis.rpop("training_queue"))
    RecordingTrainer.seen = {}
    process_training_task(task, fake_redis, app.config["MODEL_FOLDER"], trainer_factory=RecordingTrainer)

    job = db.session.get(TrainingJob, task["job_id"])
    assert job.status == "completed", job.error_message
    assert job.parameters["max_text_instances"] == 14
    assert job.metrics["text_instances_used"] == 14


def test_the_cap_is_not_listed_as_a_model_setting(client, auth_headers):
    response = client.get("/api/models/available", headers=auth_headers)

    assert "max_text_instances" not in json.dumps(response.get_json())


def test_a_cap_keeps_a_rare_label(app, fake_redis, tmp_path):
    """98 civil and 2 criminal: a cap of 10 picked at random would often keep
    no criminal text instance; both stay, so the Model still sees two labels."""
    path = tmp_path / "rare.csv"
    labels = ["civil"] * 98 + ["criminal"] * 2
    pd.DataFrame({"text": [f"document number {n} about case {n}" for n in range(100)], "label": labels}).to_csv(
        path, index=False
    )
    dataset_id = _dataset(app, path, 100, "classification")

    job, seen = _run(
        app, fake_redis, dataset_id, "logistic_regression", "classification", {"max_text_instances": 10}
    )

    numbers = _numbers(seen["texts"])
    assert len(numbers) == 10
    assert {98, 99} <= set(numbers)
    assert numbers == sorted(numbers)
    assert job.status == "completed", job.error_message


def test_a_null_seed_still_picks_the_same_text_instances(app, fake_redis, tmp_path):
    dataset_id = _classifying(app, tmp_path)
    parameters = {"max_text_instances": 12, "random_state": None}

    _, first = _run(app, fake_redis, dataset_id, "naive_bayes", "classification", parameters)
    _, second = _run(app, fake_redis, dataset_id, "naive_bayes", "classification", parameters)

    assert first["texts"] == second["texts"]


def test_a_cluster_count_above_the_cap_is_refused(app):
    with app.app_context():
        dataset = Dataset(owner_id=TEST_USER_ID, name="D", file_path="x.csv", row_count=100, task_type="clustering")
        assert parameter_refusal("kmeans", {"n_clusters": 15, "max_text_instances": 10}, dataset) == {
            "error": f"Number of Clusters cannot be more than the 10 text instances set in {LABEL}.",
            "field": "n_clusters",
        }
        assert parameter_refusal("kmeans", {"n_clusters": 8, "max_text_instances": 10}, dataset) is None


class OutOfMemoryTrainer(MLModelTrainer):
    def train_classification_model(self, texts, labels, model_type, parameters):
        raise MemoryError()


def test_a_bare_memory_error_is_recorded_by_name(app, fake_redis, tmp_path):
    dataset_id = _classifying(app, tmp_path)
    with app.app_context():
        model = Model(owner_id=TEST_USER_ID, dataset_id=dataset_id, name="M", model_type="naive_bayes",
                      parameters={}, status="training")
        db.session.add(model)
        db.session.flush()
        job = TrainingJob(owner_id=TEST_USER_ID, model_id=model.id, status="pending")
        db.session.add(job)
        db.session.commit()
        dataset = db.session.get(Dataset, dataset_id)
        process_training_task(
            {"job_id": job.id, "model_id": model.id, "dataset_id": dataset_id, "model_type": "naive_bayes",
             "parameters": {}, "dataset_path": dataset.file_path, "task_type": "classification",
             "preprocessing_options": {}},
            fake_redis,
            app.config["MODEL_FOLDER"],
            trainer_factory=OutOfMemoryTrainer,
        )
        assert db.session.get(TrainingJob, job.id).error_message == "MemoryError"


def test_a_cap_below_two_per_label_keeps_one_of_every_label(app, fake_redis, tmp_path):
    """Eight labels of five text instances and a cap of 10: every label stays."""
    path = tmp_path / "many.csv"
    labels = [f"label{n % 8}" for n in range(40)]
    pd.DataFrame({"text": [f"document number {n} about case {n}" for n in range(40)], "label": labels}).to_csv(
        path, index=False
    )
    dataset_id = _dataset(app, path, 40, "classification")

    _, seen = _run(app, fake_redis, dataset_id, "naive_bayes", "classification", {"max_text_instances": 10})

    numbers = _numbers(seen["texts"])
    assert len(numbers) == 10
    assert {n % 8 for n in numbers} == set(range(8))


def test_no_cap_saved_as_null_is_the_same_setting_as_none_saved():
    from legal_ml_core.routes.models import effective_parameters

    assert effective_parameters("naive_bayes", {"max_text_instances": None}) == effective_parameters("naive_bayes", {})
