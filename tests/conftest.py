"""Shared pytest fixtures.

Test layout:
- tests/unit:        no network, no real LLM (respx, fake chat models, in-memory MCP clients)
- tests/contract:    agent I/O schemas and registry discovery
- tests/integration: @pytest.mark.integration, real APIs/models, skipped without keys
- tests/evals:       @pytest.mark.eval, small golden datasets
- tests/fixtures:    recorded responses used by unit tests
"""
