"""Unit tests for coding agent registration (Gemma 4 compat), metrics, updater, and mock Station API."""

from __future__ import annotations

import tests.isolation  # noqa: F401  first of all: no test may reach the real agent configs
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from gemma_station import app, clients, config, metrics, updater


class TestClientsMetricsAndApp(unittest.TestCase):
    def test_clients_gemma4_compatibility_no_reasoning_effort_yes_developer_role(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_file = root / "opencode.json"
            pi_file = root / "models.json"
            dsh_dir = root / "dsh"
            (dsh_dir / "profiles" / "desktop").mkdir(parents=True)
            cp_dir = root / "Code" / "User"
            cp_dir.mkdir(parents=True)

            report = clients.sync_all(
                "http://127.0.0.1:8002/v1",
                262144,
                "Artemis 31B v1.2 Q5_K_S",
                vision=True,
                write=True,
                gpu_label="RTX 5090",
                slots=2,
                subagent=131072,
                agents=("t3code", "opencode", "pi", "deepseek", "copilot"),
                opencode_file=oc_file,
                pi_file=pi_file,
                deepseek_dir=dsh_dir,
                copilot_folders=[cp_dir],
                t3_dir=root / ".t3",
            )
            self.assertEqual(report["opencode"]["status"], "ok")
            self.assertEqual(report["pi"]["status"], "ok")
            self.assertEqual(report["deepseek"]["status"], "ok")
            self.assertEqual(report["copilot"]["status"], "ok")

            oc = json.loads(oc_file.read_text(encoding="utf-8"))
            oc_m = oc["provider"]["gemma"]["models"]["gemma-4"]
            self.assertTrue(oc_m["reasoning"])
            self.assertNotIn("variants", oc_m)
            self.assertEqual(oc_m["limit"]["context"], 262144)

            pi = json.loads(pi_file.read_text(encoding="utf-8"))
            compat = pi["providers"]["gemma"]["compat"]
            self.assertTrue(compat["supportsDeveloperRole"])
            self.assertFalse(compat["supportsReasoningEffort"])

            dsh_yaml = (dsh_dir / "profiles" / "desktop" / "cordis.patch.yml").read_text(encoding="utf-8")
            self.assertIn("gemma-station:", dsh_yaml)
            self.assertIn("supportsDeveloperRole: true", dsh_yaml)
            self.assertIn("supportsReasoningEffort: false", dsh_yaml)
            self.assertNotIn("reasoningEfforts:", dsh_yaml)

            cp = json.loads((cp_dir / "chatLanguageModels.json").read_text(encoding="utf-8"))
            self.assertEqual(cp[0]["name"], "Gemma Station")
            self.assertNotIn("supportsReasoningEffort", cp[0]["models"][0])

    def test_no_agent_is_on_until_the_user_picks_one(self) -> None:
        self.assertEqual(config.Config().agents, [])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_file, pi_file = root / "opencode.json", root / "models.json"
            report = clients.sync_all(
                "http://127.0.0.1:8002/v1", 131072, "Gemma 4 31B", write=True, agents=(),
                opencode_file=oc_file, pi_file=pi_file, deepseek_dir=root / "dsh", copilot_folders=[root / "User"],
                t3_dir=root / ".t3",
            )
            self.assertEqual({entry["status"] for entry in report.values() if isinstance(entry, dict) and "status" in entry}, {"off"})
            self.assertEqual(sorted(p.name for p in root.iterdir()), [])

    def test_default_paths_point_into_the_test_home(self) -> None:
        # tests/isolation.py moved every home folder; a path a test forgets to pass lands there.
        from tests import isolation
        paths = [clients.opencode_path(), clients.pi_path(), clients.t3_home(), clients.deepseek_home(),
                 config.settings_path(), config.data_dir()]
        for path in paths:
            self.assertTrue(str(path).startswith(isolation.HOME), path)
        self.assertEqual(clients.copilot_dirs(), [])
        self.assertEqual(clients.entered_agents(), [])

    def test_an_agent_list_counts_as_a_choice_only_with_the_opt_in_mark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gemma-station.json"
            path.write_text("{}", encoding="utf-8")
            unset = config.load_config(str(path))
            self.assertTrue(unset.agents_kept)
            self.assertIsNone(unset.agents_legacy)
            self.assertEqual(unset.agents, [])

            # The example file of 0.1.0 carried its default list. That is no choice made under the opt-in rule.
            path.write_text(json.dumps({"agents": ["t3code", "opencode", "pi"]}), encoding="utf-8")
            legacy = config.load_config(str(path))
            self.assertTrue(legacy.agents_kept)
            self.assertEqual(legacy.agents_legacy, ["t3code", "opencode", "pi"])

            # Saving agents in the settings window sets the mark; from then on the list is taken as it is.
            config.save_settings({"agents": ["pi"]}, path)
            self.assertIs(json.loads(path.read_text(encoding="utf-8"))["agents_opt_in"], True)
            chosen = config.load_config(str(path))
            self.assertFalse(chosen.agents_kept)
            self.assertIsNone(chosen.agents_legacy)
            self.assertEqual(chosen.agents, ["pi"])

            config.save_settings({"agents": []}, path)
            self.assertFalse(config.load_config(str(path)).agents_kept)

            # Saving another setting does not turn a list from 0.1.0 into a choice.
            path.write_text(json.dumps({"agents": ["t3code", "opencode", "pi"]}), encoding="utf-8")
            config.save_settings({"slots": 2}, path)
            self.assertTrue(config.load_config(str(path)).agents_kept)

            path.write_text(json.dumps({"register_clients": False}), encoding="utf-8")
            off = config.load_config(str(path))
            self.assertFalse(off.agents_kept)
            self.assertEqual(off.agents, [])

    def test_an_upgrade_creates_no_agent_entry(self) -> None:
        url = "http://127.0.0.1:8002/v1"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_file, pi_file = root / "opencode.json", root / "models.json"
            dsh_dir = root / "dsh"
            (dsh_dir / "profiles" / "desktop").mkdir(parents=True)
            stable, insiders = root / "Code" / "User", root / "Code - Insiders" / "User"
            stable.mkdir(parents=True)
            insiders.mkdir(parents=True)
            (root / ".t3").mkdir()
            paths = dict(
                opencode_file=oc_file, pi_file=pi_file, deepseek_dir=dsh_dir, copilot_folders=[stable, insiders],
                t3_dir=root / ".t3",
            )
            before = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
            legacy = ["t3code", "opencode", "pi"]

            # The list of 0.1.0 with no entry anywhere: nothing is kept and nothing is written.
            self.assertEqual(clients.kept_agents(legacy, **paths), [])
            report = clients.sync_all(url, 131072, "Gemma 4 31B", write=True, agents=legacy, existing_only=True, **paths)
            self.assertEqual({report[a]["status"] for a in clients.AGENT_IDS}, {"off"})
            self.assertEqual(sorted(str(p.relative_to(root)) for p in root.rglob("*")), before)

            # 0.1.0 entered the model in OpenCode and in VS Code Stable only.
            clients.sync_all(
                url, 65536, "Gemma 4 31B", write=True, agents=("opencode", "copilot"),
                **dict(paths, copilot_folders=[stable]),
            )
            self.assertEqual(clients.kept_agents(None, **paths), ["opencode", "copilot"])
            self.assertEqual(clients.kept_agents(legacy, **paths), ["opencode"])  # Copilot was off in 0.1.0

            every = list(clients.AGENT_IDS)
            report = clients.sync_all(url, 131072, "Gemma 4 31B", write=True, agents=every, existing_only=True, **paths)
            self.assertEqual(report["opencode"]["status"], "ok")
            self.assertEqual(report["copilot"]["status"], "ok")
            self.assertEqual({report[a]["status"] for a in ("t3code", "pi", "deepseek")}, {"off"})
            self.assertFalse(pi_file.exists())
            self.assertFalse((insiders / "chatLanguageModels.json").exists())
            self.assertFalse((dsh_dir / "profiles" / "desktop" / "cordis.patch.yml").exists())
            entry = json.loads(oc_file.read_text(encoding="utf-8"))["provider"]["gemma"]["models"]["gemma-4"]
            self.assertEqual(entry["limit"]["context"], 131072)  # the entry that exists is kept up to date
            saved = json.loads((stable / "chatLanguageModels.json").read_text(encoding="utf-8"))
            self.assertEqual(saved[0]["models"][0]["contextWindow"], 131072)

            def listed() -> tuple[list[str], list[str]]:
                opencode = json.loads(oc_file.read_text(encoding="utf-8"))["provider"]["gemma"]["models"]
                copilot = json.loads((stable / "chatLanguageModels.json").read_text(encoding="utf-8"))[0]["models"]
                return list(opencode), [m["id"] for m in copilot]

            # Two slots with "Main session first" give a subagent model. 0.1.0 never listed it, so it is not
            # added to an agent the user has not chosen in this version ...
            split = dict(slots=2, subagent=32768)
            report = clients.sync_all(url, 98304, "Gemma 4 31B", write=True, agents=every, existing_only=True, **split, **paths)
            self.assertEqual(listed(), (["gemma-4"], ["gemma-4"]))
            self.assertEqual((report["opencode"]["status"], report["copilot"]["status"]), ("ok", "ok"))
            # ... a choice in the settings window adds it, and from then on it is kept up to date.
            clients.sync_all(url, 98304, "Gemma 4 31B", write=True, agents=("opencode",), **split, **paths)
            self.assertEqual(listed(), (["gemma-4", "gemma-4-subagent"], ["gemma-4"]))
            clients.sync_all(
                url, 98304, "Gemma 4 31B", write=True, agents=every, existing_only=True, slots=2, subagent=16384, **paths,
            )
            models = json.loads(oc_file.read_text(encoding="utf-8"))["provider"]["gemma"]["models"]
            self.assertEqual(models["gemma-4-subagent"]["limit"]["context"], 16384)
            self.assertEqual(listed()[1], ["gemma-4"])

            # A choice made in the settings window may create entries (not existing_only).
            report = clients.sync_all(url, 131072, "Gemma 4 31B", write=True, agents=("copilot", "pi"), **paths)
            self.assertTrue(pi_file.exists())
            self.assertTrue((insiders / "chatLanguageModels.json").exists())

    def test_copilot_and_deepseek_count_only_with_our_own_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "Code" / "User"
            folder.mkdir(parents=True)
            models_file = folder / "chatLanguageModels.json"
            # Same name, another vendor: apply_copilot would add a second group, so this is not ours.
            models_file.write_text(json.dumps([{"name": "Gemma Station", "vendor": "ollama", "models": [{"id": "gemma-4"}]}]), encoding="utf-8")
            self.assertFalse(clients.copilot_holds_model(folder))
            models_file.write_text(json.dumps([{"name": "Gemma Station", "vendor": "customendpoint", "models": []}]), encoding="utf-8")
            self.assertFalse(clients.copilot_holds_model(folder))
            models_file.write_text(json.dumps([{"name": "Gemma Station", "vendor": "customendpoint", "models": [{"id": "gemma-4"}]}]), encoding="utf-8")
            self.assertTrue(clients.copilot_holds_model(folder))

        foreign = "\n".join([
            "- id: llm-pi-ai",
            "  name: '@deepseek-ai/dsh-llm-pi-ai'",
            "  config:",
            "    providers:",
            "      my-box:",
            "        baseUrl: http://10.0.0.5:9000/v1",
            "        models:",
            "          - id: gemma-4",
            "- id: another-plugin",
            "  config:",
            "    note: gemma-station: is mentioned here",
            "",
        ])
        self.assertEqual(clients.deepseek_own_block(foreign), [])
        self.assertFalse(clients.deepseek_holds_model(foreign))
        ours = clients.apply_deepseek(foreign, clients.deepseek_provider("http://127.0.0.1:8002/v1", 131072, "Gemma 4 31B", False, "", 1, 0))
        self.assertTrue(clients.deepseek_holds_model(ours))
        self.assertIn("my-box:", ours)
        self.assertEqual(clients.deepseek_own_block(ours)[0].strip(), "gemma-station:")

    def test_only_the_entries_of_our_models_list_count_as_our_models(self) -> None:
        def patch_file(*provider_lines: str) -> str:
            return "\n".join([
                "- id: llm-pi-ai",
                "  name: '@deepseek-ai/dsh-llm-pi-ai'",
                "  config:",
                "    providers:",
                "      gemma-station:",
                *("        " + line for line in provider_lines),
                "",
            ])

        # `id: gemma-4-subagent` as text, in a nested list and in another list: none of them is a model of ours.
        text = patch_file(
            "displayName: \"Gemma Station\"",
            "note: |",
            "  - id: gemma-4-subagent",
            "  id: gemma-4-subagent",
            "models:",
            "  - id: gemma-4   # the main model",
            "    name: \"Gemma 4 31B\"",
            "    description: >",
            "      id: gemma-4-subagent",
            "    input:",
            "    - id: gemma-4-subagent",
            "    aliases:",
            "      - id: gemma-4-subagent",
            "other:",
            "  - id: gemma-4-subagent",
        )
        self.assertEqual(clients.deepseek_own_models(text), ["gemma-4"])
        self.assertTrue(clients.deepseek_holds_model(text))
        self.assertFalse(clients.deepseek_holds_model(text, clients.SUBAGENT_MODEL_ID))

        # The spellings YAML allows for a list entry are read.
        compact = patch_file(
            "models:",
            "- id: 'gemma-4'",
            "  name: x",
            "- name: y",
            "  id: \"gemma-4-subagent\"",
            "baseURL: z",
        )
        self.assertEqual(clients.deepseek_own_models(compact), ["gemma-4", "gemma-4-subagent"])
        bare = patch_file("models:", "  -", "    id: gemma-4", "    name: x")
        self.assertEqual(clients.deepseek_own_models(bare), ["gemma-4"])
        # An entry that is text or an inline list has no fields, whatever stands below it.
        for opener in ("- |", "- >", "- [", "- some text"):
            entry = patch_file("models:", "  - id: gemma-4", f"  {opener}", "    id: gemma-4-subagent", "    ]")
            self.assertEqual(clients.deepseek_own_models(entry), ["gemma-4"], opener)
        # An id is read whole or not at all.
        for written, read in (
            ("'gemma-4-subagent''-other'", "gemma-4-subagent'-other"),
            ('"gemma-4-subagent\\"-other"', 'gemma-4-subagent"-other'),
            ("'gemma-4-subagent", None), ('"gemma-4-subagent', None), ("|", None), ("[gemma-4-subagent]", None),
            ("gemma-4-subagent   # ours", "gemma-4-subagent"),
        ):
            listed = clients.deepseek_own_models(patch_file("models:", "  - id: gemma-4", f"  - id: {written}"))
            self.assertEqual(listed, ["gemma-4"] + ([read] if read else []), written)
            self.assertEqual(clients.deepseek_holds_model(
                patch_file("models:", "  - id: gemma-4", f"  - id: {written}"), clients.SUBAGENT_MODEL_ID,
            ), read == "gemma-4-subagent", written)
        twice = patch_file("models:", "  - id: gemma-4", "models:", "  - id: gemma-4-subagent")
        self.assertEqual(clients.deepseek_own_models(twice), [])
        # A dash line that is indented like no key of the entry is not one of its fields.
        odd = patch_file("models:", "  -   id: gemma-4", "    - id: gemma-4-subagent")
        self.assertEqual(clients.deepseek_own_models(odd), ["gemma-4"])

        # A value that is text, or inline YAML, holds no entry Gemma Station would edit.
        self.assertEqual(clients.deepseek_own_models(patch_file("models: |", "  - id: gemma-4")), [])
        self.assertEqual(clients.deepseek_own_models(patch_file("models: [{id: gemma-4}]")), [])
        as_text = "\n".join([
            "- id: llm-pi-ai",
            "  config:",
            "    providers: |",
            "      gemma-station:",
            "        models:",
            "          - id: gemma-4",
            "",
        ])
        self.assertEqual(clients.deepseek_own_block(as_text), [])
        self.assertFalse(clients.deepseek_holds_model(as_text))

        # What Gemma Station writes itself is read back.
        provider = clients.deepseek_provider("http://127.0.0.1:8002/v1", 98304, "Gemma 4 31B", True, "", 2, 32768)
        self.assertEqual(clients.deepseek_own_models(clients.apply_deepseek("", provider)), ["gemma-4", "gemma-4-subagent"])

        # Kept, not chosen: the text in our provider does not make the subagent model ours.
        with tempfile.TemporaryDirectory() as tmp:
            dsh_dir = Path(tmp) / "dsh"
            target = dsh_dir / "profiles" / "desktop" / "cordis.patch.yml"
            target.parent.mkdir(parents=True)
            target.write_text(text, encoding="utf-8")
            paths = dict(
                opencode_file=Path(tmp) / "opencode.json", pi_file=Path(tmp) / "models.json", deepseek_dir=dsh_dir,
                copilot_folders=[], t3_dir=Path(tmp) / ".t3",
            )
            report = clients.sync_all(
                "http://127.0.0.1:8002/v1", 98304, "Gemma 4 31B", write=True, agents=("deepseek",), existing_only=True,
                slots=2, subagent=32768, **paths,
            )
            self.assertEqual(report["deepseek"]["status"], "off")
            self.assertEqual(target.read_text(encoding="utf-8"), text)  # the file is not written at all

    def test_deepseek_is_only_written_after_it_was_chosen(self) -> None:
        url = "http://127.0.0.1:8002/v1"
        with tempfile.TemporaryDirectory() as tmp:
            dsh_dir = Path(tmp) / "dsh"
            patch_file = dsh_dir / "profiles" / "desktop" / "cordis.patch.yml"
            patch_file.parent.mkdir(parents=True)
            env_file = dsh_dir / ".env"
            paths = dict(
                opencode_file=Path(tmp) / "opencode.json", pi_file=Path(tmp) / "models.json", deepseek_dir=dsh_dir,
                copilot_folders=[], t3_dir=Path(tmp) / ".t3",
            )
            split = dict(slots=2, subagent=32768)

            def files() -> tuple[bytes, bytes]:
                return patch_file.read_bytes(), env_file.read_bytes()

            # An earlier version entered the model. Whatever the file looks like afterwards (as written, or
            # edited by hand in ways a line reader can misread), an upgrade does not write it.
            clients.sync_all(url, 131072, "Gemma 4 31B", write=True, agents=("deepseek",), **paths)
            as_written = patch_file.read_text(encoding="utf-8")
            by_hand = (
                as_written,
                as_written.replace("          - id: gemma-4\n", "          - id: gemma-4\n          - {id: gemma-4-subagent}\n"),
                as_written.replace("          - id: gemma-4\n", "          - id: gemma-4\n          - |\n            id: gemma-4-subagent\n"),
                as_written.replace("        models:\n", "        note: |\n          - id: gemma-4-subagent\n        models:\n"),
            )
            self.assertEqual(len(set(by_hand)), 4)
            for text in by_hand:
                patch_file.write_text(text, encoding="utf-8")
                env_file.write_text("OTHER=1\n", encoding="utf-8")  # the user took our key out of their .env
                before = files()
                self.assertEqual(clients.entered_agents(**paths), ["deepseek"])  # it does hold the model ...
                self.assertEqual(clients.kept_agents(None, **paths), [])  # ... and is not kept without a choice
                self.assertEqual(clients.kept_agents(["deepseek"], **paths), [])
                # The last one is what an upgrade passes: the kept agents, which no longer name DeepSeek.
                for agents in (("deepseek",), None, list(clients.AGENT_IDS), clients.kept_agents(None, **paths)):
                    # Two guards, each tested on its own: sync_all does not get as far as the DeepSeek writer ...
                    with mock.patch.object(clients, "_sync_deepseek", side_effect=AssertionError("called")):
                        report = clients.sync_all(
                            url, 98304, "Gemma 4 31B", write=True, agents=agents, existing_only=True, **split, **paths,
                        )
                    self.assertEqual(report["deepseek"]["status"], "off")
                    self.assertIn("Choose it under Settings", report["deepseek"]["detail"])
                    self.assertEqual(files(), before)
                # ... and the writer itself refuses when it is asked to keep, not to enter.
                direct = clients._sync_deepseek(
                    dsh_dir, base_url=url, context=98304, variant="Gemma 4 31B", vision=False, gpu_label="", slots=2,
                    api_key="", subagent=32768, write=True, new_entries=False,
                )
                self.assertEqual(direct["status"], "off")
                self.assertEqual(files(), before)

            # Chosen in the settings window: the entry is written, with the subagent model and the key.
            patch_file.write_text(as_written, encoding="utf-8")
            report = clients.sync_all(url, 98304, "Gemma 4 31B", write=True, agents=("deepseek",), **split, **paths)
            self.assertEqual(report["deepseek"]["status"], "ok")
            listed = clients.deepseek_own_models(patch_file.read_text(encoding="utf-8"))
            self.assertEqual(listed, ["gemma-4", "gemma-4-subagent"])
            self.assertIn("98304", patch_file.read_text(encoding="utf-8"))
            self.assertIn(clients.DSH_KEY_NAME, env_file.read_text(encoding="utf-8"))
            self.assertIn("OTHER=1", env_file.read_text(encoding="utf-8"))

            # Without the model in it, kept mode has nothing to say about the file either.
            patch_file.write_text("[]\n", encoding="utf-8")
            report = clients.sync_all(url, 98304, "Gemma 4 31B", write=True, agents=("deepseek",), existing_only=True, **paths)
            self.assertEqual(report["deepseek"]["status"], "off")
            self.assertNotIn("Choose it under Settings", report["deepseek"]["detail"])
            self.assertEqual(patch_file.read_text(encoding="utf-8"), "[]\n")

    def test_agents_an_earlier_version_entered_are_kept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_file, pi_file = root / "opencode.json", root / "models.json"
            dsh_dir = root / "dsh"
            (dsh_dir / "profiles" / "desktop").mkdir(parents=True)
            cp_dir = root / "Code" / "User"
            cp_dir.mkdir(parents=True)
            paths = dict(
                opencode_file=oc_file, pi_file=pi_file, deepseek_dir=dsh_dir, copilot_folders=[cp_dir],
                t3_dir=root / ".t3",
            )
            self.assertEqual(clients.entered_agents(**paths), [])

            clients.sync_all(
                "http://127.0.0.1:8002/v1", 131072, "Gemma 4 31B", write=True, agents=("opencode", "copilot"), **paths,
            )
            self.assertEqual(clients.entered_agents(**paths), ["opencode", "copilot"])
            # Choosing T3 Code writes OpenCode and Pi. With the model in OpenCode only, keeping T3 Code would
            # create a Pi entry that was never there, so it does not count yet.
            (root / ".t3").mkdir()
            kept = clients.entered_agents(**paths)
            self.assertEqual(kept, ["opencode", "copilot"])
            clients.sync_all("http://127.0.0.1:8002/v1", 131072, "Gemma 4 31B", write=True, agents=kept, **paths)
            self.assertFalse(pi_file.exists())

            clients.sync_all(
                "http://127.0.0.1:8002/v1", 131072, "Gemma 4 31B", write=True, agents=("pi", "deepseek"), **paths,
            )
            self.assertEqual(clients.entered_agents(**paths), ["t3code", "opencode", "pi", "deepseek", "copilot"])

            # A config that cannot be parsed counts as without the model and is not touched.
            oc_file.write_text("{ not json", encoding="utf-8")
            self.assertNotIn("opencode", clients.entered_agents(**paths))
            self.assertNotIn("t3code", clients.entered_agents(**paths))
            self.assertEqual(oc_file.read_text(encoding="utf-8"), "{ not json")

    def test_a_provider_gemma_that_is_not_ours_is_left_alone(self) -> None:
        url = "http://127.0.0.1:8002/v1"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oc_file, pi_file = root / "opencode.json", root / "models.json"
            paths = dict(
                opencode_file=oc_file, pi_file=pi_file, deepseek_dir=root / "dsh", copilot_folders=[],
                t3_dir=root / ".t3",
            )
            foreign_oc = {"provider": {"gemma": {
                "npm": "@ai-sdk/openai-compatible", "name": "My Gemma box",
                "options": {"baseURL": "http://10.0.0.5:9000/v1"}, "models": {"gemma-4": {"name": "mine"}},
            }}}
            foreign_pi = {"providers": {"gemma": {
                "baseUrl": "http://10.0.0.5:9000/v1", "api": "openai-completions", "models": [{"id": "gemma-4"}],
            }}}
            oc_text, pi_text = json.dumps(foreign_oc, indent=2), json.dumps(foreign_pi, indent=2)
            oc_file.write_text(oc_text, encoding="utf-8")
            pi_file.write_text(pi_text, encoding="utf-8")

            # Not counted as entered by an earlier version, although id and model name match.
            self.assertEqual(clients.entered_agents(**paths), [])
            for write in (False, True):
                report = clients.sync_all(url, 131072, "Gemma 4 31B", write=write, agents=("opencode", "pi"), **paths)
                for agent in ("opencode", "pi"):
                    self.assertEqual(report[agent]["status"], "error", (agent, write))
                    self.assertIn("did not create", report[agent]["detail"])
            self.assertEqual(oc_file.read_text(encoding="utf-8"), oc_text)
            self.assertEqual(pi_file.read_text(encoding="utf-8"), pi_text)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["models.json", "opencode.json"])

            # An entry that an earlier Gemma Station wrote carries the name and is updated as before.
            ours = {"provider": {"gemma": {"name": "Gemma Station", "options": {"baseURL": "http://127.0.0.1:1/v1"}}}}
            oc_file.write_text(json.dumps(ours), encoding="utf-8")
            report = clients.sync_all(url, 131072, "Gemma 4 31B", write=True, agents=("opencode",), **paths)
            self.assertEqual(report["opencode"]["status"], "ok")
            saved = json.loads(oc_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["provider"]["gemma"]["options"]["baseURL"], url)

    def test_choosing_agents_replaces_the_old_register_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gemma-station.json"
            path.write_text(json.dumps({"register_clients": False}), encoding="utf-8")
            first = config.load_config(str(path))
            self.assertEqual((first.agents, first.register_clients), ([], True))

            config.save_settings({"agents": ["opencode"]}, path)
            again = config.load_config(str(path))
            self.assertEqual(again.agents, ["opencode"])
            self.assertTrue(again.register_clients)
            self.assertFalse(again.register_locked)

            # Saving something else leaves a switch that is off alone.
            path.write_text(json.dumps({"register_clients": False, "agents": ["pi"]}), encoding="utf-8")
            config.save_settings({"slots": 2}, path)
            self.assertFalse(config.load_config(str(path)).register_clients)

            # --no-register-clients holds for the whole run.
            locked = config.load_config(str(path), {"register_clients": False})
            self.assertTrue(locked.register_locked)
            self.assertFalse(locked.register_clients)

    def test_metrics_tracker_mtp_4pos(self) -> None:
        prom = "\n".join([
            "llamacpp:requests_processing 1",
            "llamacpp:requests_deferred 0",
            "llamacpp:prompt_tokens_total 1000",
            "llamacpp:prompt_tokens_cached_total 4000",
            "llamacpp:prompt_seconds_total 0.5",
            "llamacpp:tokens_predicted_total 200",
            "llamacpp:tokens_predicted_seconds_total 2.0",
            "llamacpp:spec_decode_num_drafts_total 100",
            "llamacpp:spec_decode_num_draft_tokens_total 400",
            "llamacpp:spec_decode_num_accepted_tokens_total 240",
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 85',
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 70',
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="2"} 50',
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="3"} 35',
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="4"} 0',
        ])
        tracker = metrics.Tracker(context_limit=262144)
        live = tracker.update(metrics.extract(metrics.parse_prometheus(prom)), now=100.0)
        self.assertEqual(live["tokens_per_round"], 3.4)
        self.assertEqual(len(live["per_pos"]), 4)
        self.assertAlmostEqual(live["cache_hit_rate"], 0.8, places=3)

    def test_updater_version_and_sha256(self) -> None:
        self.assertTrue(updater.is_newer("0.2.0", "0.1.0"))
        self.assertFalse(updater.is_newer("0.1.0", "0.1.0"))
        self.assertTrue(updater.is_newer("0.2.0", "0.2.0-rc.1"))
        digest = "a" * 64
        self.assertEqual(
            updater.parse_sha256_file(f"{digest}  Gemma-Station-Setup-0.2.0.exe\n", "Gemma-Station-Setup-0.2.0.exe"),
            digest,
        )

    def test_mock_station_http_endpoints(self) -> None:
        cfg = config.Config(
            preset="artemis-v1.2-q5ks-32g",
            mock=True,
            open_window=False,
            autostart=False,
            api_port=app._free_port(),
            station_port=app._free_port(),
        )
        station = app.Station(cfg)
        station.serve()
        try:
            base = f"http://127.0.0.1:{cfg.station_port}"
            with urllib.request.urlopen(f"{base}/api/ping", timeout=3) as resp:
                ping = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(ping["app"], "gemma-station")

            req = urllib.request.Request(f"{base}/api/settings", headers={"X-Station-Token": station.token})
            with urllib.request.urlopen(req, timeout=3) as resp:
                sdata = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(sdata["model"], "gemma-4")
            self.assertIn("gemma4-creative", sdata["tuning_profiles"])
            self.assertTrue(len(sdata["drafter_options"]) >= 5)

            with urllib.request.urlopen(f"{base}/", timeout=3) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("Gemma Station", html)
            self.assertIn(station.token, html)
        finally:
            station.shutdown()


if __name__ == "__main__":
    unittest.main()
