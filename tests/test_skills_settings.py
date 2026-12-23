import os
import shutil
import unittest
from pathlib import Path
from unittest import mock
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QLabel

from core.config import AgentConfig
from core.model_profiles import ModelProfileStore
from tools import skills
from ui.theme import ACCENT_BLUE, MODEL_DIALOG_MUTED, build_stylesheet
from ui.widgets.dialogs import ModelSettingsDialog


class SkillsSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path.cwd() / ".tmp_tests" / uuid4().hex
        self.root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.root, True)
        config = AgentConfig(SKILLS_DIR=self.root / "skills", DISABLED_SKILLS=[])
        skills.set_runtime_config(config)
        self.addCleanup(skills.set_runtime_config, None)
        self.payload = {
            "active_profile": "demo",
            "profiles": [{"id": "demo", "provider": "openai", "model": "demo"}],
            "session_size": 64000,
            "llm_api_mode": "chat",
        }

    def write_skill(self, name):
        folder = self.root / "skills" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Instructions for {name}\n---\nPrivate instructions for {name}",
            encoding="utf-8",
        )

    def dialog(self, payload):
        with mock.patch.object(ModelSettingsDialog, "_schedule_fetch"):
            dialog = ModelSettingsDialog(payload)
        self.addCleanup(dialog.close)
        return dialog

    def test_skill_title_has_distinct_color_before_and_after_refresh(self):
        self.write_skill("first")
        dialog = self.dialog(self.payload)
        dialog.setStyleSheet(build_stylesheet())
        page = dialog.skills_page

        for refreshed in (False, True):
            with self.subTest(refreshed=refreshed):
                if refreshed:
                    page.refresh_button.click()
                content = page.scroll.widget()
                title = content.findChild(QLabel, "SkillsSettingsSkillTitle")
                description = content.findChild(QLabel, "ModelSettingsMeta")
                self.assertIsNotNone(title)
                self.assertIsNotNone(description)
                self.assertEqual(title.text(), "first")
                self.assertEqual(description.text(), "Instructions for first")
                title.ensurePolished()
                description.ensurePolished()
                title_color = title.palette().color(QPalette.WindowText).name()
                description_color = description.palette().color(QPalette.WindowText).name()
                self.assertEqual(title_color, ACCENT_BLUE.lower())
                self.assertEqual(description_color, MODEL_DIALOG_MUTED.lower())
                self.assertNotEqual(title_color, description_color)

    def test_refresh_and_save_skills_without_restart(self):
        self.write_skill("first")
        dialog = self.dialog(self.payload)
        page = dialog.skills_page
        self.assertEqual(set(page.switches), {"first"})
        self.assertEqual(page.switches["first"].objectName(), "ToolAvailabilitySwitch")
        page.switches["first"].setChecked(False)
        self.write_skill("second")
        page.refresh_button.click()
        self.assertEqual(set(page.switches), {"first", "second"})
        self.assertFalse(page.switches["first"].isChecked())
        self.assertTrue(page.switches["second"].isChecked())
        self.assertIn("second", skills.build_skills_prompt_block())

        store = ModelProfileStore(self.root / "config.json")
        saved = []
        dialog.profiles_saved.connect(lambda payload: saved.append(store.save(payload)))
        dialog.tabs.setCurrentWidget(page)
        dialog.save_button.click()
        self.assertEqual(saved[-1]["disabled_skills"], ["first"])
        self.assertEqual(store.load()["disabled_skills"], ["first"])

        config = AgentConfig(SKILLS_DIR=self.root / "skills", DISABLED_SKILLS=saved[-1]["disabled_skills"])
        skills.set_runtime_config(config)
        self.assertNotIn("<name>first</name>", skills.build_skills_prompt_block())
        reopened = self.dialog(store.load())
        self.assertFalse(reopened.skills_page.switches["first"].isChecked())
        self.assertTrue(reopened.skills_page.switches["second"].isChecked())
        reopened.skills_page.switches["first"].setChecked(True)
        reopened.tabs.setCurrentWidget(reopened.skills_page)
        reopened.save_button.click()
        self.assertEqual(reopened.result_payload()["disabled_skills"], [])

    def test_empty_folder_can_be_refreshed_and_saved_without_profiles(self):
        dialog = self.dialog({"profiles": [], "session_size": 64000, "llm_api_mode": "chat"})
        self.assertEqual(dialog.skills_page.switches, {})
        self.write_skill("new-skill")
        dialog.skills_page.refresh_button.click()
        dialog.skills_page.switches["new-skill"].setChecked(False)
        dialog.tabs.setCurrentWidget(dialog.skills_page)
        self.assertTrue(dialog.save_button.isEnabled())
        dialog.save_button.click()
        self.assertEqual(dialog.result_payload()["disabled_skills"], ["new-skill"])
