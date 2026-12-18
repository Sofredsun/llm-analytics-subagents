import pytest
from pydantic import ValidationError

from src.schema import Assignment


@pytest.mark.parametrize("override", [
    {"assignee": "coordinator"},
    {"task": " "},
    {"expected_result": " "},
    {"links": ["/local/page"]},
])
def test_assignment_rejects_invalid_payload(override):
    payload = {"assignee": "data_analyst", "task": "Изучи CSV.", "expected_result": "Сводка."}
    with pytest.raises(ValidationError):
        Assignment.model_validate({**payload, **override})
