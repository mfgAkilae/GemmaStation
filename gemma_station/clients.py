"""Idempotent registration of Gemma 4 with chosen coding agents.

Supports T3 Code (via OpenCode and Pi), OpenCode, Pi, DeepSeek Harness, and Copilot in VS Code.
Every writer performs atomic writes with readback verification and keeps a backup before the first change.

Gemma 4 compatibility notes (checked against llama-server and the Gemma 4 chat templates):
- Supports the `developer` role (`supportsDeveloperRole = True`)
- Thinking is on or off (`enable_thinking` via `--reasoning on/off`); there is no `reasoning_effort`
  (`supportsReasoningEffort = False`), which avoids `reasoning_effort "..." is not supported` errors.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from .config import AGENT_IDS, MODEL_ID, OUTPUT_LIMIT, SUBAGENT_MODEL_ID

PROVIDER_ID = "gemma"
PROVIDER_NAME = "Gemma Station"
OWN_PROVIDER = "gemma-station"
OWN_PROVIDER_NAME = "Gemma Station"
MODEL_SLUG = f"{PROVIDER_ID}/{MODEL_ID}"
SUBAGENT_SLUG = f"{PROVIDER_ID}/{SUBAGENT_MODEL_ID}"
DSH_PLUGIN_ID = "llm-pi-ai"
DSH_PLUGIN_NAME = "@deepseek-ai/dsh-llm-pi-ai"
DSH_KEY_NAME = "GEMMA_STATION_API_KEY"
PLACEHOLDERS = {"EMPTY", "dummy", "not-needed", "lm-studio", "ollama", "local"}

AGENTS = {
    "t3code": "T3 Code",
    "opencode": "OpenCode",
    "pi": "Pi",
    "deepseek": "DeepSeek Harness",
    "copilot": "Copilot (VS Code)",
}
assert tuple(AGENTS) == AGENT_IDS

_CREDENTIAL_KEY = re.compile(
    r"(?:x[-_])?api[_-]?key|password|secret|token|(?:auth|access|refresh|id)[_-]?token|"
    r"client[_-]?secret|private[_-]?key|authorization|cookies?|set[-_]cookies?",
    re.I,
)


def _format_ctx_label(context: int) -> str:
    if context >= 1_048_576:
        return "1M"
    return f"{context // 1024}K"


def model_name(
    context: int,
    variant: str = "",
    gpu_label: str = "",
    slots: int = 1,
    role: str = "",
) -> str:
    lead = variant if (variant and "gemma" in variant.lower()) else " ".join(part for part in ("Gemma 4", variant) if part)
    base = " ".join(part for part in (lead, role) if part).strip()
    suffix = f" ({gpu_label})" if gpu_label else ""
    slot_tag = f" - {slots} slots" if slots > 1 else ""
    return f"{base} - {_format_ctx_label(context)}{suffix}{slot_tag}"


def subagent_entry(subagent: int, context: int, present: bool, new_entries: bool = True) -> int:
    """The context to write for the subagent model, 0 for no entry.

    An entry that is already there is kept and brought up to date. Without `new_entries` a missing one is
    not created: that is the rule until the user has chosen agents in this version.
    """
    if not present and not new_entries:
        return 0
    return subagent or (context if present else 0)


def _home() -> Path:
    return Path(os.environ.get("USERPROFILE") or str(Path.home()))


def opencode_path() -> Path:
    return _home() / ".config" / "opencode" / "opencode.json"


def pi_path() -> Path:
    agent_dir = os.environ.get("PI_CODING_AGENT_DIR")
    if agent_dir:
        return Path(agent_dir) / "models.json"
    return _home() / ".pi" / "agent" / "models.json"


def t3_home() -> Path:
    return _home() / ".t3"


def deepseek_home() -> Path:
    return Path(os.environ["DSH_HOME"]) if os.environ.get("DSH_HOME") else _home() / ".dsh"


def deepseek_path(home: Path | None = None) -> Path:
    return (home or deepseek_home()) / "profiles" / "desktop" / "cordis.patch.yml"


def copilot_dirs() -> list[Path]:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or _home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = _home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or _home() / ".config")
    return [base / name / "User" for name in ("Code", "Code - Insiders") if (base / name / "User").is_dir()]


def write_key_file(key_file: Path, api_key: str) -> None:
    if not api_key:
        key_file.unlink(missing_ok=True)
        return
    if key_file.is_file() and key_file.read_text(encoding="ascii", errors="replace") == api_key:
        return
    key_file.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(handle, "w", encoding="ascii", newline="") as stream:
        stream.write(api_key)


def has_plaintext_credential(value) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if _CREDENTIAL_KEY.fullmatch(key) and isinstance(item, str) and item \
                    and not item.startswith(("{env:", "{file:")) and item not in PLACEHOLDERS:
                return True
            if has_plaintext_credential(item):
                return True
    if isinstance(value, list):
        return any(has_plaintext_credential(item) for item in value)
    return False


def _load(path: Path, root: type = dict):
    if not path.exists():
        return root(), ""
    text = path.read_text(encoding="utf-8-sig")
    value = json.loads(text) if text.strip() else root()
    if not isinstance(value, root):
        raise ValueError(f"{path.name}: root must be a JSON {'object' if root is dict else 'array'}")
    return value, text


def _child(parent: dict, key: str) -> dict:
    value = parent.get(key)
    if value is None:
        value = {}
        parent[key] = value
    if not isinstance(value, dict):
        raise ValueError(f"'{key}' must be a JSON object")
    return value


def _write_text(path: Path, original_text: str, rendered: str) -> str | None:
    backup = None
    if original_text:
        backup_path = path.with_name(f"{path.name}.bak-gemma-{datetime.now():%Y%m%d}")
        if not backup_path.exists():
            backup_path.write_text(original_text, encoding="utf-8", newline="")
            backup = str(backup_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            stream.write(rendered)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    if path.read_text(encoding="utf-8") != rendered:
        raise RuntimeError(f"{path.name}: readback does not match written file")
    return backup


def _write(path: Path, original_text: str, updated, trailing_newline: bool) -> str | None:
    rendered = json.dumps(updated, ensure_ascii=False, indent=2) + ("\n" if trailing_newline else "")
    backup = _write_text(path, original_text, rendered)
    if json.loads(path.read_text(encoding="utf-8")) != updated:
        raise RuntimeError(f"{path.name}: readback does not match written JSON")
    return backup


class ForeignProviderError(ValueError):
    """The agent's config already has a provider with our id that Gemma Station did not write."""


def _is_own_provider(entry) -> bool:
    """True for an entry Gemma Station may write: none yet, an empty one, or one that carries its name.

    Every version of Gemma Station writes the name, so an entry with another name (or none) is the user's own
    provider that happens to use the id `gemma`.
    """
    if entry is None or entry == {}:
        return True
    return isinstance(entry, dict) and entry.get("name") == PROVIDER_NAME


def _own_provider(parent: dict, agent: str) -> dict:
    if not _is_own_provider(parent.get(PROVIDER_ID)):
        raise ForeignProviderError(
            f"{agent} already has its own provider '{PROVIDER_ID}', which Gemma Station did not create. "
            f"It is left unchanged. Rename that provider in the {agent} config to connect {agent}."
        )
    return _child(parent, PROVIDER_ID)


def _listed(models: list, model_id: str) -> dict | None:
    return next((item for item in models if isinstance(item, dict) and item.get("id") == model_id), None)


def _entry(models: list, model_id: str) -> dict:
    found = _listed(models, model_id)
    if found is None:
        found = {"id": model_id}
        models.append(found)
    return found


# ---- OpenCode ----------------------------------------------------------------


def _opencode_model(entry: dict, name: str, context: int, vision: bool) -> None:
    entry["name"] = name
    entry["reasoning"] = True
    # Gemma 4 rejects reasoning_effort in its Jinja template; ensure no stale effort option remains
    if isinstance(entry.get("options"), dict):
        entry["options"].pop("reasoningEffort", None)
    entry.pop("variants", None)
    limit = _child(entry, "limit")
    limit["context"] = context
    if not isinstance(limit.get("output"), int):
        limit["output"] = OUTPUT_LIMIT
    if vision:
        entry["attachment"] = True
    else:
        entry.pop("attachment", None)


def apply_opencode(
    config: dict,
    base_url: str,
    context: int,
    variant: str = "",
    vision: bool = False,
    gpu_label: str = "",
    slots: int = 1,
    api_key: str = "",
    key_file: Path | None = None,
    subagent: int = 0,
    new_entries: bool = True,
) -> dict:
    updated = copy.deepcopy(config)
    provider = _own_provider(_child(updated, "provider"), "OpenCode")
    provider["npm"] = "@ai-sdk/openai-compatible"
    provider["name"] = PROVIDER_NAME
    opts = _child(provider, "options")
    opts["baseURL"] = base_url
    if api_key and key_file:
        opts["apiKey"] = f"{{file:{key_file}}}"
    elif not api_key and isinstance(opts.get("apiKey"), str) and opts["apiKey"].startswith("{file:"):
        opts.pop("apiKey", None)
    models = _child(provider, "models")
    sub = subagent_entry(subagent, context, SUBAGENT_MODEL_ID in models, new_entries)
    _opencode_model(_child(models, MODEL_ID), model_name(context, variant, gpu_label, slots), context, vision)
    if sub:
        _opencode_model(
            _child(models, SUBAGENT_MODEL_ID),
            model_name(sub, variant, gpu_label, slots, "subagent"),
            sub,
            vision,
        )
    return updated


# ---- Pi ----------------------------------------------------------------------


def _pi_model(entry: dict, name: str, context: int, vision: bool) -> None:
    entry["name"] = name
    entry["reasoning"] = True
    entry.pop("thinkingLevelMap", None)
    entry["input"] = ["text", "image"] if vision else ["text"]
    entry["cost"] = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
    entry["contextWindow"] = context
    entry["maxTokens"] = OUTPUT_LIMIT


def apply_pi(
    config: dict,
    base_url: str,
    context: int,
    variant: str = "",
    vision: bool = False,
    gpu_label: str = "",
    slots: int = 1,
    api_key: str = "",
    key_file: Path | None = None,
    subagent: int = 0,
    new_entries: bool = True,
) -> dict:
    updated = copy.deepcopy(config)
    provider = _own_provider(_child(updated, "providers"), "Pi")
    updated.setdefault("$schema", "https://pi.dev/schemas/models.schema.json")
    provider["name"] = PROVIDER_NAME
    provider["baseUrl"] = base_url
    provider["api"] = "openai-completions"
    if api_key:
        provider["apiKey"] = api_key
    else:
        provider.setdefault("apiKey", "local")
    compat = _child(provider, "compat")
    compat["supportsReasoningEffort"] = False  # Gemma 4 uses boolean thinking, not reasoning_effort
    compat["supportsDeveloperRole"] = True     # Gemma 4 templates accept developer & system roles
    compat["maxTokensField"] = "max_tokens"
    compat["supportsStore"] = False
    models = provider.get("models")
    if models is None:
        models = []
        provider["models"] = models
    if not isinstance(models, list):
        raise ValueError("'models' must be a list")
    sub = subagent_entry(subagent, context, _listed(models, SUBAGENT_MODEL_ID) is not None, new_entries)
    _pi_model(_entry(models, MODEL_ID), model_name(context, variant, gpu_label, slots), context, vision)
    if sub:
        _pi_model(
            _entry(models, SUBAGENT_MODEL_ID),
            model_name(sub, variant, gpu_label, slots, "subagent"),
            sub,
            vision,
        )
    return updated


# ---- Copilot in VS Code ------------------------------------------------------


def _copilot_model(entry: dict, name: str, context: int, vision: bool, base_url: str) -> None:
    entry["name"] = name
    entry["url"] = f"{base_url}/chat/completions"
    entry["toolCalling"] = True
    entry["vision"] = vision
    entry["contextWindow"] = context
    entry["maxOutputTokens"] = OUTPUT_LIMIT
    entry["thinking"] = True
    entry.pop("supportsReasoningEffort", None)
    entry.pop("reasoningEffortFormat", None)


def _copilot_group(groups) -> dict | None:
    """Gemma Station's model group in a VS Code `chatLanguageModels.json`, None when it has none."""
    if not isinstance(groups, list):
        return None
    return next(
        (
            item for item in groups
            if isinstance(item, dict) and item.get("name") == OWN_PROVIDER_NAME and item.get("vendor") == "customendpoint"
        ),
        None,
    )


def copilot_holds_model(folder: Path) -> bool:
    """True when this VS Code folder already lists the model in Gemma Station's group. Reads only."""
    try:
        group = _copilot_group(_load(folder / "chatLanguageModels.json", list)[0])
    except (OSError, ValueError):
        return False
    models = group.get("models") if group else None
    return isinstance(models, list) and _listed(models, MODEL_ID) is not None


def apply_copilot(
    groups: list,
    base_url: str,
    context: int,
    variant: str = "",
    vision: bool = False,
    gpu_label: str = "",
    slots: int = 1,
    api_key: str = "",
    key_file: Path | None = None,
    subagent: int = 0,
    new_entries: bool = True,
) -> list:
    updated = copy.deepcopy(groups)
    group = _copilot_group(updated)
    if group is None:
        group = {"name": OWN_PROVIDER_NAME, "vendor": "customendpoint"}
        updated.append(group)
    group["apiType"] = "chat-completions"
    models = group.get("models")
    if not isinstance(models, list):
        models = []
        group["models"] = models
    sub = subagent_entry(subagent, context, _listed(models, SUBAGENT_MODEL_ID) is not None, new_entries)
    _copilot_model(_entry(models, MODEL_ID), model_name(context, variant, gpu_label, slots), context, vision, base_url)
    if sub:
        _copilot_model(
            _entry(models, SUBAGENT_MODEL_ID),
            model_name(sub, variant, gpu_label, slots, "subagent"),
            sub,
            vision,
            base_url,
        )
    return updated


# ---- DeepSeek Harness (block-style YAML without external deps) ---------------


def deepseek_provider(
    base_url: str,
    context: int,
    variant: str = "",
    vision: bool = False,
    gpu_label: str = "",
    slots: int = 1,
    subagent: int = 0,
) -> dict:
    return {
        "displayName": PROVIDER_NAME,
        "api": "openai-completions",
        "baseURL": base_url,
        "apiKeyEnv": DSH_KEY_NAME,
        "compat": {
            "supportsStore": False,
            "supportsDeveloperRole": True,
            "supportsReasoningEffort": False,
            "maxTokensField": "max_tokens",
        },
        "models": [
            {
                "id": model_id,
                "name": model_name(size, variant, gpu_label, slots, role),
                "contextWindow": size,
                "maxTokens": OUTPUT_LIMIT,
                "input": ["text", "image"] if vision else ["text"],
            }
            for model_id, size, role in ((MODEL_ID, context, ""), (SUBAGENT_MODEL_ID, subagent, "subagent"))
            if size
        ],
    }


def _yaml_scalar(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict) and not value:
        return "{}"
    if isinstance(value, list) and not value:
        return "[]"
    text = str(value)
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", text) and text.lower() not in (
        "true", "false", "null", "yes", "no", "on", "off", "y", "n", "~",
    ):
        return text
    return json.dumps(text, ensure_ascii=False)


def yaml_lines(value, indent: int) -> list[str]:
    pad = " " * indent
    lines: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{pad}{key}:")
                lines += yaml_lines(item, indent + 2)
            else:
                lines.append(f"{pad}{key}: {_yaml_scalar(item)}")
    else:
        for item in value:
            if isinstance(item, dict) and item:
                nested = yaml_lines(item, indent + 2)
                nested[0] = f"{pad}- {nested[0].lstrip()}"
                lines += nested
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
    return lines


_YAML_KEY = re.compile(r"^(?P<lead>\s*(?:-\s+)?)(?P<key>[^\s:#'\"][^:#]*?|\"[^\"]*\"|'[^']*')\s*:(?:\s+(?P<rest>.*))?$")


def _meaningful(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("#")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _key_at(line: str) -> tuple[int, str, str] | None:
    match = _YAML_KEY.match(line)
    if not match:
        return None
    rest = (match.group("rest") or "").strip()
    if rest.startswith("#"):
        rest = ""
    return len(match.group("lead")), match.group("key").strip("'\""), rest


def _block_end(lines: list[str], start: int, indent: int, stop: int) -> int:
    end = start + 1
    for index in range(start + 1, stop):
        if not _meaningful(lines[index]):
            continue
        if _indent(lines[index]) <= indent:
            break
        end = index + 1
    return end


def _find_key(lines: list[str], start: int, stop: int, indent: int, key: str) -> int | None:
    for index in range(start, stop):
        if _meaningful(lines[index]):
            found = _key_at(lines[index])
            if found and found[0] == indent and found[1] == key:
                return index
    return None


def _child_indent(lines: list[str], line: int, end: int, parent_indent: int) -> int:
    for index in range(line + 1, end):
        if _meaningful(lines[index]):
            return _indent(lines[index])
    return parent_indent + 2


def _open_block(lines: list[str], index: int, indent: int, key: str) -> None:
    found = _key_at(lines[index])
    rest = found[2] if found else ""
    if rest in ("{}", "", "null", "~"):
        lines[index] = " " * indent + f"{key}:"
        return
    raise ValueError(f"'{key}' is written inline; Gemma Station only edits block style.")


def deepseek_own_block(text: str) -> list[str]:
    """The lines of Gemma Station's provider in the DeepSeek patch file, [] when it has none. Reads only.

    Follows the path `apply_deepseek` writes to (plugin entry, config, providers, our provider), so a
    provider of the same name elsewhere in the file, or the model id under another provider, does not count.
    """
    lines = text.splitlines()
    items = [index for index, line in enumerate(lines) if re.match(r"-(\s|$)", line)]
    entry = None
    for position, start in enumerate(items):
        stop = items[position + 1] if position + 1 < len(items) else len(lines)
        names = {}
        for index in range(start, stop):
            found = _key_at(lines[index]) if _meaningful(lines[index]) else None
            if found and found[0] == 2 and found[1] in ("id", "name"):
                names[found[1]] = found[2].strip("'\"")
        if names.get("id") == DSH_PLUGIN_ID or ("id" not in names and names.get("name") == DSH_PLUGIN_NAME):
            entry = (start, stop)
    if entry is None:
        return []
    start, stop = entry
    config_idx = _find_key(lines, start, stop, 2, "config")
    if config_idx is None or not _opens_block(lines[config_idx]):
        return []
    config_end = _block_end(lines, config_idx, 2, stop)
    inner = _child_indent(lines, config_idx, config_end, 2)
    providers = _find_key(lines, config_idx + 1, config_end, inner, "providers")
    if providers is None or not _opens_block(lines[providers]):
        return []
    providers_end = _block_end(lines, providers, inner, stop)
    child = _child_indent(lines, providers, providers_end, inner)
    own = _find_key(lines, providers + 1, providers_end, child, OWN_PROVIDER)
    if own is None or not _opens_block(lines[own]):
        return []
    return lines[own:_block_end(lines, own, child, stop)]


def _opens_block(line: str) -> bool:
    """True for `key:` with nothing but a comment after it. A value on the line (`key: |`, `key: {}`) is text or
    inline YAML, and what follows it is not read as keys."""
    found = _key_at(line)
    return bool(found) and found[2] == ""


def _yaml_value(rest: str) -> str | None:
    """The scalar after `key:` when it is one complete plain or quoted scalar on this line, else None."""
    rest = rest.strip()
    single = re.fullmatch(r"'((?:[^']|'')*)'\s*(#.*)?", rest)
    if single:
        return single.group(1).replace("''", "'")
    double = re.fullmatch(r'("(?:[^"\\]|\\.)*")\s*(#.*)?', rest)
    if double:
        try:
            value = json.loads(double.group(1))
        except ValueError:
            return None
        return value if isinstance(value, str) else None
    plain = re.sub(r"\s+#.*$", "", rest).strip()
    if not plain or plain[0] in "'\"|>[{&*!%@`":
        return None  # text block, inline list or map, anchor, tag, or a quote that does not close here
    return plain


def deepseek_own_models(text: str) -> list[str]:
    """The model ids Gemma Station's own provider lists: the `id` field of each entry of its `models` list.

    Only the entries themselves count. An `id:` further down (in a nested list, in a description, in a block of
    text) is not a model of ours, and neither is one in a `models` value that is not a block list.
    """
    block = deepseek_own_block(text)
    if not block:
        return []
    stop = len(block)
    inner = _child_indent(block, 0, stop, _indent(block[0]))
    models = _find_key(block, 1, stop, inner, "models")
    if models is None or not _opens_block(block[models]):
        return []
    if _find_key(block, models + 1, stop, inner, "models") is not None:
        return []  # `models` twice: which list counts is the reader's guess, so none does
    ids: list[str] = []
    item_indent: int | None = None  # where the dashes of the list stand
    key_indent: int | None = None  # where the keys of the current entry stand
    for line in block[models + 1:]:
        if not _meaningful(line):
            continue
        indent = _indent(line)
        dash = re.match(r"-(\s|$)", line.lstrip(" ")) is not None
        if item_indent is None:
            if not dash or indent < inner:
                break  # no block list under `models`
            item_indent = indent
        if indent < item_indent or (indent == item_indent and not dash):
            break  # the list is over
        found = _key_at(line)
        if indent == item_indent:  # a new entry; its first key may stand on the dash line
            bare = re.fullmatch(r"-\s*(#.*)?", line.strip()) is not None
            # -1: the entry is no mapping (`- |`, `- [`, `- text`), so nothing below it is one of its fields.
            key_indent = found[0] if found else (None if bare else -1)
        elif key_indent is None:
            key_indent = indent  # `-` on a line of its own: the keys follow below it
        if found and found[0] == key_indent and found[1] == "id" and (indent == item_indent or not dash):
            value = _yaml_value(found[2])
            if value is not None:
                ids.append(value)
    return ids


def deepseek_holds_model(text: str, model_id: str = MODEL_ID) -> bool:
    """True when Gemma Station's own provider lists this model. The same id under another provider does not count."""
    return model_id in deepseek_own_models(text)


def apply_deepseek(text: str, provider: dict) -> str:
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    if [line.strip() for line in lines if _meaningful(line)] == ["[]"]:
        lines = [line for line in lines if line.strip() != "[]"]
    items = [index for index, line in enumerate(lines) if re.match(r"-(\s|$)", line)]
    if any(_meaningful(line) and _indent(line) == 0 and not line.startswith("-") for line in lines):
        raise ValueError("The patch file is not a list of plugin entries; it is left as it is")
    entry = None
    for position, start in enumerate(items):
        stop = items[position + 1] if position + 1 < len(items) else len(lines)
        names = {}
        for index in range(start, stop):
            found = _key_at(lines[index]) if _meaningful(lines[index]) else None
            if found and found[0] == 2 and found[1] in ("id", "name"):
                names[found[1]] = found[2].strip("'\"")
        if names.get("id") == DSH_PLUGIN_ID or ("id" not in names and names.get("name") == DSH_PLUGIN_NAME):
            entry = (start, stop)
    block = yaml_lines({OWN_PROVIDER: provider}, 0)

    def placed(indent: int) -> list[str]:
        return [" " * indent + line for line in block]

    if entry is None:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += [
            f"- id: {DSH_PLUGIN_ID}",
            f"  name: {_yaml_scalar(DSH_PLUGIN_NAME)}",
            "  config:",
            "    providers:",
            *placed(6),
        ]
        return newline.join(lines) + newline
    start, stop = entry
    config_idx = _find_key(lines, start, stop, 2, "config")
    if config_idx is None:
        end = _block_end(lines, start, 0, stop)
        lines[end:end] = ["  config:", "    providers:", *placed(6)]
        return newline.join(lines) + newline
    _open_block(lines, config_idx, 2, "config")
    config_end = _block_end(lines, config_idx, 2, stop)
    inner = _child_indent(lines, config_idx, config_end, 2)
    providers = _find_key(lines, config_idx + 1, config_end, inner, "providers")
    if providers is None:
        lines[config_end:config_end] = [" " * inner + "providers:", *placed(inner + 2)]
        return newline.join(lines) + newline
    _open_block(lines, providers, inner, "providers")
    providers_end = _block_end(lines, providers, inner, stop)
    child = _child_indent(lines, providers, providers_end, inner)
    own = _find_key(lines, providers + 1, providers_end, child, OWN_PROVIDER)
    if own is None:
        lines[providers_end:providers_end] = placed(child)
    else:
        lines[own:_block_end(lines, own, child, stop)] = placed(child)
    return newline.join(lines) + newline


def apply_dotenv(text: str, name: str, value: str) -> str:
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = [line for line in text.splitlines() if not re.match(rf"\s*(export\s+)?{re.escape(name)}\s*=", line)]
    if value:
        lines.append(f"{name}={value}")
    return newline.join(lines) + newline if lines else ""


# ---- Sync / registration across all chosen agents ----------------------------


def entered_agents(
    opencode_file: Path | None = None,
    pi_file: Path | None = None,
    t3_dir: Path | None = None,
    deepseek_dir: Path | None = None,
    copilot_folders: list[Path] | None = None,
) -> list[str]:
    """The agents whose configs already hold the model.

    Version 0.1.0 switched T3 Code, OpenCode and Pi on by default. Agents are opt-in now, so a settings file
    without an agent choice keeps exactly the agents an earlier version entered the model in. Reads only; a
    config it cannot read counts as without the model, and so does a provider `gemma` that is not ours.

    T3 Code has no config of its own: choosing it writes OpenCode and Pi. It therefore counts only when both
    already hold the model, so keeping it never creates an entry that was not there.
    """
    def loaded(path: Path, root: type = dict):
        try:
            return _load(path, root)[0]
        except (OSError, ValueError):
            return root()

    def section(parent, key: str) -> dict:
        value = parent.get(key) if isinstance(parent, dict) else None
        return value if isinstance(value, dict) else {}

    found = set()
    opencode_provider = section(section(loaded(opencode_file or opencode_path()), "provider"), PROVIDER_ID)
    if _is_own_provider(opencode_provider) and MODEL_ID in section(opencode_provider, "models"):
        found.add("opencode")
    pi_provider = section(section(loaded(pi_file or pi_path()), "providers"), PROVIDER_ID)
    pi_models = pi_provider.get("models")
    if _is_own_provider(pi_provider) and isinstance(pi_models, list) and _listed(pi_models, MODEL_ID) is not None:
        found.add("pi")
    if {"opencode", "pi"} <= found and (t3_dir or t3_home()).is_dir():
        found.add("t3code")  # T3 Code uses the models of OpenCode and Pi
    try:
        text = deepseek_path(deepseek_dir).read_text(encoding="utf-8-sig")
    except (OSError, ValueError):
        text = ""
    if deepseek_holds_model(text):
        found.add("deepseek")
    folders = copilot_dirs() if copilot_folders is None else copilot_folders
    if any(copilot_holds_model(folder) for folder in folders):
        found.add("copilot")
    return [agent for agent in AGENT_IDS if agent in found]


# Agents whose config is only written after the user chose them in this version, never to keep an entry of
# an earlier version up to date. DeepSeek Harness keeps its providers in a YAML file that Gemma Station edits
# line by line, without a YAML parser. That is exact for the entry it writes itself, but in a file edited by
# hand it cannot tell for certain which lines are its own entry. So without a choice it reads that file and
# never writes it.
KEPT_ONLY_BY_CHOICE = frozenset({"deepseek"})
WAITS_FOR_CHOICE = "Its entry is left as it is. Choose it under Settings and Gemma Station keeps it up to date."


def kept_agents(legacy: list | None, **paths) -> list[str]:
    """The agents an upgrade keeps up to date: those whose configs already hold the model.

    `legacy` is the agent list a settings file from 0.1.0 carries, None when it has none. It only narrows
    the result (an agent switched off there stays off); it never adds an agent whose config lacks the model.
    Agents in KEPT_ONLY_BY_CHOICE are never kept.
    """
    held = [agent for agent in entered_agents(**paths) if agent not in KEPT_ONLY_BY_CHOICE]
    return held if legacy is None else [agent for agent in held if agent in legacy]


def _not_selected(agent_id: str, path, detail: str | None = None) -> dict:
    return {
        "id": agent_id,
        "client": AGENTS[agent_id],
        "status": "off",
        "selected": False,
        "detail": detail or "Not selected. Gemma Station leaves its config unchanged.",
        "path": str(path),
    }


def _sync_json_agent(
    agent_id: str,
    path: Path,
    updater,
    *,
    base_url: str,
    context: int,
    variant: str,
    vision: bool,
    gpu_label: str,
    slots: int,
    api_key: str,
    key_file: Path | None,
    subagent: int,
    write: bool,
    must_exist: bool = False,
    root: type = dict,
    selected: bool = True,
    new_entries: bool = True,
) -> dict:
    label = AGENTS[agent_id]
    try:
        exists = path.exists()
        if must_exist and not path.parent.is_dir():
            return {
                "id": agent_id,
                "client": label,
                "status": "missing",
                "selected": selected,
                "detail": f"{label} is not installed here",
                "path": str(path),
            }
        current, raw = _load(path, root)
        updated = updater(
            current,
            base_url,
            context,
            variant,
            vision,
            gpu_label,
            slots=slots,
            api_key=api_key,
            key_file=key_file,
            subagent=subagent,
            new_entries=new_entries,
        )
        ctx_tag = _format_ctx_label(context) + (f" + subagent {_format_ctx_label(subagent)}" if subagent else "")
        if updated == current and exists:
            return {
                "id": agent_id,
                "client": label,
                "status": "ok",
                "selected": selected,
                "detail": f"Registered ({ctx_tag})",
                "path": str(path),
            }
        if not write:
            return {
                "id": agent_id,
                "client": label,
                "status": "outdated" if exists else "missing",
                "selected": selected,
                "detail": "Will be updated on start" if exists else "Will be created on start",
                "path": str(path),
            }
        backup = _write(path, raw, updated, trailing_newline=(raw.endswith("\n") if raw else True))
        detail = f"Updated ({ctx_tag})" + (", backup saved" if backup else "")
        return {
            "id": agent_id,
            "client": label,
            "status": "ok",
            "selected": selected,
            "detail": detail,
            "path": str(path),
            "backup": backup,
        }
    except Exception as exc:
        return {
            "id": agent_id,
            "client": label,
            "status": "error",
            "selected": selected,
            "detail": str(exc),
            "path": str(path),
        }


def _sync_deepseek(
    home: Path,
    *,
    base_url: str,
    context: int,
    variant: str,
    vision: bool,
    gpu_label: str,
    slots: int,
    api_key: str,
    subagent: int,
    write: bool,
    new_entries: bool = True,
) -> dict:
    path = deepseek_path(home)
    label = AGENTS["deepseek"]
    if not new_entries:
        return _not_selected("deepseek", path, WAITS_FOR_CHOICE)  # kept, not chosen: see KEPT_ONLY_BY_CHOICE
    try:
        if not path.parent.is_dir():
            return {
                "id": "deepseek",
                "client": label,
                "status": "missing",
                "selected": True,
                "detail": f"{label} is not installed here",
                "path": str(path),
            }
        text = path.read_text(encoding="utf-8-sig") if path.exists() else ""
        sub = subagent_entry(subagent, context, deepseek_holds_model(text, SUBAGENT_MODEL_ID))
        updated = apply_deepseek(
            text,
            deepseek_provider(base_url, context, variant, vision, gpu_label, slots, sub),
        )
        env_path = home / ".env"
        env_text = env_path.read_text(encoding="utf-8-sig") if env_path.exists() else ""
        env_updated = apply_dotenv(env_text, DSH_KEY_NAME, api_key or "local")
        ctx_tag = _format_ctx_label(context) + (f" + subagent {_format_ctx_label(sub)}" if sub else "")
        if updated == text and env_updated == env_text:
            return {
                "id": "deepseek",
                "client": label,
                "status": "ok",
                "selected": True,
                "detail": f"Registered ({ctx_tag})",
                "path": str(path),
            }
        if not write:
            return {
                "id": "deepseek",
                "client": label,
                "status": "outdated",
                "selected": True,
                "detail": "Will be updated on start",
                "path": str(path),
            }
        backup = _write_text(path, text, updated) if updated != text else None
        if env_updated != env_text:
            env_path.write_text(env_updated, encoding="utf-8", newline="")
            if os.name != "nt":
                env_path.chmod(0o600)
        detail = f"Updated ({ctx_tag})" + (", backup saved" if backup else "")
        return {
            "id": "deepseek",
            "client": label,
            "status": "ok",
            "selected": True,
            "detail": detail,
            "path": str(path),
            "backup": backup,
        }
    except Exception as exc:
        return {
            "id": "deepseek",
            "client": label,
            "status": "error",
            "selected": True,
            "detail": str(exc),
            "path": str(path),
        }


def _sync_copilot(
    folders: list[Path],
    *,
    base_url: str,
    context: int,
    variant: str,
    vision: bool,
    gpu_label: str,
    slots: int,
    api_key: str,
    subagent: int,
    write: bool,
    new_entries: bool = True,
) -> dict:
    label = AGENTS["copilot"]
    if not folders:
        return {
            "id": "copilot",
            "client": label,
            "status": "missing",
            "selected": True,
            "detail": "VS Code is not installed here",
            "path": "chatLanguageModels.json",
        }
    results = [
        _sync_json_agent(
            "copilot",
            folder / "chatLanguageModels.json",
            apply_copilot,
            base_url=base_url,
            context=context,
            variant=variant,
            vision=vision,
            gpu_label=gpu_label,
            slots=slots,
            api_key=api_key,
            key_file=None,
            subagent=subagent,
            write=write,
            must_exist=True,
            root=list,
            selected=True,
            new_entries=new_entries,
        )
        for folder in folders
    ]
    worst = next((r for state in ("error", "outdated", "missing") for r in results if r["status"] == state), results[0])
    combined = {**worst, "path": "; ".join(r["path"] for r in results)}
    if api_key and combined["status"] == "ok":
        combined["detail"] += ". Enter the API key once in VS Code under Chat -> Manage Models"
    return combined


def sync_all(
    base_url: str,
    context: int,
    variant: str = "",
    vision: bool = False,
    write: bool = True,
    gpu_label: str = "",
    *,
    slots: int = 1,
    api_key: str = "",
    key_file: Path | None = None,
    subagent: int = 0,
    agents=None,
    opencode_file: Path | None = None,
    pi_file: Path | None = None,
    deepseek_dir: Path | None = None,
    copilot_folders: list[Path] | None = None,
    t3_dir: Path | None = None,
    existing_only: bool = False,
) -> dict:
    """Check or update every selected coding agent in the dashboard status shape.

    With `existing_only` no entry is created: only config files that already hold the model are kept up to
    date, and a subagent model that is not listed there is not added. That is the rule while the user has not
    chosen agents in this version (an upgrade from 0.1.0).
    """
    chosen = set(AGENT_IDS if agents is None else agents)
    if write and key_file is not None:
        write_key_file(key_file, api_key)

    oc_path = opencode_file or opencode_path()
    p_path = pi_file or pi_path()
    dsh_home = deepseek_dir or deepseek_home()
    cp_dirs = copilot_dirs() if copilot_folders is None else copilot_folders
    t3_root = t3_dir or t3_home()
    waits: set[str] = set()  # agents that hold the model but are only written after a choice
    if existing_only:
        cp_dirs = [folder for folder in cp_dirs if copilot_holds_model(folder)]
        entered = set(entered_agents(oc_path, p_path, t3_root, dsh_home, cp_dirs))
        # Whether or not the caller still lists them: an upgrade passes the result of kept_agents, which
        # has dropped these agents already, and the row should still say why the entry is not updated.
        waits = entered & KEPT_ONLY_BY_CHOICE
        chosen &= entered - KEPT_ONLY_BY_CHOICE

    need_oc = "opencode" in chosen or "t3code" in chosen
    need_pi = "pi" in chosen or "t3code" in chosen

    common = dict(
        base_url=base_url,
        context=context,
        variant=variant,
        vision=vision,
        gpu_label=gpu_label,
        slots=slots,
        api_key=api_key,
        key_file=key_file,
        subagent=subagent,
        write=write,
        new_entries=not existing_only,
    )

    oc_res = (
        _sync_json_agent("opencode", oc_path, apply_opencode, selected="opencode" in chosen, **common)
        if need_oc
        else _not_selected("opencode", oc_path)
    )
    pi_res = (
        _sync_json_agent("pi", p_path, apply_pi, selected="pi" in chosen, **common)
        if need_pi
        else _not_selected("pi", p_path)
    )

    if "t3code" in chosen:
        if not t3_root.is_dir() and oc_res["status"] == "ok" and pi_res["status"] == "ok":
            t3_status, t3_detail = "ok", f"OpenCode & Pi ready ({_format_ctx_label(context)})"
        else:
            subs = (oc_res, pi_res)
            worst = next((r for st in ("error", "outdated", "missing") for r in subs if r["status"] == st), subs[0])
            t3_status = worst["status"]
            t3_detail = worst["detail"] if t3_status != "ok" else f"OpenCode & Pi ready ({_format_ctx_label(context)})"
        t3_res = {
            "id": "t3code",
            "client": AGENTS["t3code"],
            "status": t3_status,
            "selected": True,
            "detail": t3_detail,
            "path": f"{oc_path}; {p_path}",
        }
    else:
        t3_res = _not_selected("t3code", t3_root)

    dsh_res = (
        _sync_deepseek(
            dsh_home,
            base_url=base_url,
            context=context,
            variant=variant,
            vision=vision,
            gpu_label=gpu_label,
            slots=slots,
            api_key=api_key,
            subagent=subagent,
            write=write,
            new_entries=not existing_only,
        )
        if "deepseek" in chosen
        else _not_selected("deepseek", deepseek_path(dsh_home), WAITS_FOR_CHOICE if "deepseek" in waits else None)
    )
    cp_res = (
        _sync_copilot(
            cp_dirs,
            base_url=base_url,
            context=context,
            variant=variant,
            vision=vision,
            gpu_label=gpu_label,
            slots=slots,
            api_key=api_key,
            subagent=subagent,
            write=write,
            new_entries=not existing_only,
        )
        if "copilot" in chosen
        else _not_selected("copilot", "chatLanguageModels.json")
    )

    return {
        "t3code": t3_res,
        "opencode": oc_res,
        "pi": pi_res,
        "deepseek": dsh_res,
        "copilot": cp_res,
    }


def register_all(
    base_url: str,
    context: int,
    variant: str = "",
    vision: bool = False,
    gpu_label: str = "",
    **kwargs,
) -> dict:
    return sync_all(base_url, context, variant, vision, write=True, gpu_label=gpu_label, **kwargs)
