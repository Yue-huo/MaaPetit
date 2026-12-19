"""Keep offline collection independent of the native AgentServer transport."""
from importlib.util import find_spec
from unittest.mock import create_autospec

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--native-agent-registration",
        action="store_true",
        help="Use real MaaFramework registration for integration checks.",
    )


def pytest_configure(config: pytest.Config) -> None:
    # Action modules register at import time, before fixtures can run. The
    # docs-only CI environment intentionally has no MaaFramework installed.
    if config.getoption("--native-agent-registration") or find_spec("maa") is None:
        return

    from maa.agent.agent_server import AgentServer

    # Keep the real decorators, handler constructors and MaaPetit registries.
    # Only replace the two calls that initialize the native transport.
    # unittest.patch.stopall() in individual tests must not end this session scope.
    overrides = pytest.MonkeyPatch()
    config.add_cleanup(overrides.undo)
    for method in ("register_custom_action", "register_custom_recognition"):
        offline = create_autospec(getattr(AgentServer, method), return_value=True)
        overrides.setattr(AgentServer, method, staticmethod(offline))
