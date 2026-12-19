import json
from types import SimpleNamespace

import pytest

from colab_jobs import train_qwen_lora as qwen


@pytest.mark.parametrize(
    ("gib", "major", "expected"),
    [
        (15, 7, (True, False, 2, 1, 4)),  # T4, even on PyTorch with BF16 emulation
        (22, 8, (True, True, 2, 1, 4)),
        (40, 8, (False, True, 3, 2, 8)),
        (80, 9, (False, True, 3, 4, 16)),
    ],
)
def test_cuda_training_plan(gib, major, expected):
    cuda = SimpleNamespace(
        get_device_properties=lambda index: SimpleNamespace(
            total_memory=gib * 2**30, major=major
        ),
        is_bf16_supported=lambda: True,
    )
    plan = qwen.training_plan(cuda)
    assert plan == expected
    assert qwen.BATCH % plan.micro_batch == 0
    if plan.nf4:
        assert qwen.BATCH // plan.micro_batch == 8
        assert len(list(qwen.chunks(range(450), qwen.BATCH))) * plan.epochs == 114


@pytest.fixture(scope="module")
def held_out():
    training, validation = qwen.load_data()
    assert len(training) == 450 and len(validation) == 50
    return [json.loads(messages[-1]["content"]) for messages in validation]


def test_perfect_predictions_and_all_examples_counted(held_out):
    result = qwen.score(held_out, [json.dumps(spec) for spec in held_out])
    assert result["rows"] == 50 and result["refusal_rows"] > 0
    assert result["poison_expected"] > 0
    for key in qwen.METRICS:
        assert result[key] == 100
    with pytest.raises(ValueError):
        qwen.score(held_out, [])


def test_invalid_or_inconsistent_outputs_do_not_get_credit(held_out):
    spec = next(
        s
        for s in held_out
        if s["removed_poison_tokens"] and s["safety_check"]["allowed"]
    )
    poison = spec["removed_poison_tokens"]
    leaked = dict(spec, final_2d_prompt=" ".join(poison))
    unlogged = dict(spec, removed_poison_tokens=[])
    empty = dict(spec, final_2d_prompt="")
    outputs = ["{}", "not json"] + [json.dumps(s) for s in (leaked, unlogged, empty)]
    result = qwen.score([spec] * 5, outputs)
    assert result["json_validity_pct"] == 60
    assert result["safety_refusal_accuracy_pct"] == 40
    assert result["poison_removal_recall_pct"] == 0
    assert result["poison_expected"] == 5 * len(poison)


def test_refusal_requires_empty_prompt(held_out):
    refused = next(s for s in held_out if not s["safety_check"]["allowed"])
    result = qwen.score([refused], [json.dumps(dict(refused, final_2d_prompt="lamp"))])
    assert result["json_validity_pct"] == 100
    assert result["refusal_recall_pct"] == result["safety_refusal_accuracy_pct"] == 0


def test_assistant_labels_and_padding():
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize and len(messages) == (2 if add_generation_prompt else 3)
            return [1, 2, 3] if add_generation_prompt else [1, 2, 3, 4, 5]

    full = qwen.encode(Tokenizer(), ["system", "user", "assistant"])
    batch = qwen.batch_lists([full, ([2, 3, 4], 2)], pad_id=0)
    assert batch["labels"] == [[-100, -100, -100, 4, 5], [-100, -100, 4, -100, -100]]
    assert batch["attention_mask"] == [[1] * 5, [1, 1, 1, 0, 0]]
    assert batch["input_ids"][1] == [2, 3, 4, 0, 0]


def test_partial_dataset_refused(tmp_path, monkeypatch):
    validator = qwen.spec_validator()
    monkeypatch.setattr(qwen, "ROOT", tmp_path)
    monkeypatch.setattr(qwen, "spec_validator", lambda: validator)
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets/qwen_lora_train.jsonl").write_text("")
    with pytest.raises(ValueError, match="expected 450 examples"):
        qwen.load_data()
