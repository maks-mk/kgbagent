import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import agent
import core.config as config_module
from core.config import AgentConfig
from core.providers.factory import create_runtime_llm
from ui.window_components.main_window import MainWindow


class OptionalModelStartupTests(unittest.TestCase):
    def make_config(self, **overrides):
        values = {"PROVIDER": "openai", "OPENAI_MODEL": "gpt-4o"}
        values.update(overrides)
        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(config_module, "BASE_DIR", Path(temp_dir)):
                with mock.patch.dict(os.environ, {}, clear=True):
                    return AgentConfig(_env_file=None, **values)

    def test_missing_and_blank_provider_keys_mean_no_model_credentials(self):
        no_key = self.make_config()
        blank_key = self.make_config(OPENAI_API_KEY="   ")

        self.assertFalse(no_key.has_model_credentials)
        self.assertFalse(blank_key.has_model_credentials)
        self.assertIsNone(create_runtime_llm(no_key))
        self.assertIsNone(create_runtime_llm(blank_key))

    def test_openai_base_url_allows_keyless_runtime_model(self):
        config = self.make_config(OPENAI_BASE_URL="http://localhost:8000/v1")

        self.assertTrue(config.has_model_credentials)

    def test_compiled_agent_builds_without_llm_or_tool_binding(self):
        config = self.make_config()
        tool = object()
        registry = SimpleNamespace(
            tools=[tool],
            tool_metadata={"example": object()},
            loader_status=[],
            model_capabilities={},
            config=None,
            checkpoint_info=None,
            checkpoint_runtime=None,
            cleanup_callbacks=[],
            available_tools=lambda: [tool],
            active_tools=lambda: [tool],
            mcp_tool_groups=lambda: [],
            register_cleanup_callback=lambda callback: None,
        )
        checkpoint = SimpleNamespace(to_dict=lambda: {}, checkpointer=object())
        compiled_app = object()
        workflow = SimpleNamespace(compile=mock.Mock(return_value=compiled_app))

        with (
            mock.patch.object(agent, "AgentNodes") as nodes_constructor,
            mock.patch.object(agent, "create_agent_workflow", return_value=workflow) as workflow_factory,
        ):
            result, returned_registry = agent.build_compiled_agent(config, registry, checkpoint)

        self.assertIs(result, compiled_app)
        self.assertIs(returned_registry, registry)
        self.assertIsNone(nodes_constructor.call_args.kwargs["llm"])
        self.assertIsNone(nodes_constructor.call_args.kwargs["llm_with_tools"])
        self.assertEqual(nodes_constructor.call_args.kwargs["tools"], [tool])
        workflow_factory.assert_called_once_with(nodes_constructor.return_value, config, tools_enabled=False)

    def test_settings_tooltip_prompts_for_model_when_no_active_profile(self):
        window = SimpleNamespace(
            model_profiles_payload={"active_profile": None, "profiles": []},
            settings_action=mock.Mock(),
            settings_button=mock.Mock(),
            _clear_model_selector_menu=mock.Mock(),
            model_chip=mock.Mock(),
            reasoning_chip=mock.Mock(),
            no_models_label=mock.Mock(),
            open_settings_inline_button=mock.Mock(),
        )

        MainWindow._refresh_model_selector(window)

        expected = "Add and enable a model in Settings → Models to use the agent."
        window.settings_action.setToolTip.assert_called_once_with(expected)
        window.settings_button.setToolTip.assert_called_once_with(expected)


if __name__ == "__main__":
    unittest.main()
