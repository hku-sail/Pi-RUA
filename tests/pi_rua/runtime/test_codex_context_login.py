from types import SimpleNamespace

import pytest


def test_context_isolation_keeps_normal_login_home_without_persistent_skill_writes(tmp_path, monkeypatch):
    pytest.importorskip("openai_codex")
    import pi_rua.runtime.mcp.http as mcp
    from pi_rua.runtime.agents.codex.agent import CodexAgent
    from pi_rua.runtime.context.prompt import Prompt
    from pi_rua.runtime.tools.toolkit import Toolkit

    login_home = tmp_path / "existing-login-home"
    monkeypatch.setenv("CODEX_HOME", str(login_home))
    monkeypatch.setattr(
        mcp,
        "HttpMcpServer",
        lambda *a, **k: SimpleNamespace(start=lambda: "http://127.0.0.1:12345/mcp/", stop=lambda: None),
    )
    seen = {}

    def run_sdk(sdk, config, turn_options, turn_input, max_turns, state, *args, **kwargs):
        seen.update(config=config, isolated=kwargs["isolated"])
        state.update(texts=[], episode_ended=True)

    monkeypatch.setattr(CodexAgent, "_run_sdk_session", staticmethod(run_sdk))
    agent = CodexAgent(isolate_context=True, isolated=False, shell_tools=False, web_search="disabled")
    try:
        agent.run(
            prompt=Prompt(system="Only perception", user="Observe"),
            task="Observe",
            toolkit=Toolkit(),
            executor=SimpleNamespace(get_tool_schemas=lambda: []),
            session_dir=tmp_path / "run",
        )
    finally:
        agent.close()
    assert seen["config"].env["CODEX_HOME"] == str(login_home)
    assert not seen["isolated"]  # No global skills/config/write RPC.
    overrides = seen["config"].config_overrides
    for required in (
        "features.shell_tool=false",
        "features.unified_exec=false",
        "features.view_image=false",
        "features.plugins=false",
        "features.apps=false",
        "features.multi_agent=false",
        "project_doc_max_bytes=0",
        "skills.include_instructions=false",
    ):
        assert required in overrides
    assert not login_home.exists()
