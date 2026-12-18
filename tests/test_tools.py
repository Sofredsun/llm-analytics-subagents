import pytest

from src.roles import ToolDenied, dispatch
from src.schema import ToolCall


@pytest.mark.parametrize(("role", "tool", "arguments"), [
    ("data_analyst", "search", {"query": "DEU coal 2020"}),
    ("web_researcher", "analyze", {
        "iso_codes": ["DEU"], "years": [2020], "metrics": ["coal_share_elec"],
        "chart_metric": "coal_share_elec",
    }),
    ("coordinator", "read_page", {"url": "https://example.org/"}),
])
def test_dispatch_denies_a_tool_outside_the_role_registry(role, tool, arguments):
    call = ToolCall(action="call_tool", tool=tool, arguments=arguments, rationale="Проверка прав.")

    def forbidden_handler(_):
        pytest.fail("Диспетчер вызвал инструмент другой роли.")

    with pytest.raises(ToolDenied):
        dispatch(role, call, {tool: forbidden_handler})
