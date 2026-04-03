from __future__ import annotations

import ast
import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


ROOT = Path(__file__).resolve().parents[1]
SCHEMAS_ROOT = ROOT / "schemas"
BLOCKED_POSITION_LIMIT_IMPORTS = {
    "position_limits",
    "schemas.position_limits",
}
HIDDEN_MODULES = (
    "position_limits",
    "schemas",
    "schemas.position_limits",
)


class BotLoadError(RuntimeError):
    pass


def repo_relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _uses_blocked_position_limit_import(node: ast.AST) -> bool:
    if isinstance(node, ast.Import):
        return any(alias.name in BLOCKED_POSITION_LIMIT_IMPORTS for alias in node.names)

    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        if module in BLOCKED_POSITION_LIMIT_IMPORTS:
            return True
        if module == "schemas":
            return any(alias.name == "position_limits" for alias in node.names)

    return False


def ensure_bot_has_standalone_position_limits(bot_path: Path) -> None:
    try:
        source = bot_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BotLoadError(f"Could not read bot source from {repo_relative(bot_path)}") from exc

    try:
        tree = ast.parse(source, filename=str(bot_path))
    except SyntaxError as exc:
        raise BotLoadError(
            f"Could not parse {repo_relative(bot_path)}: {exc.msg} (line {exc.lineno})"
        ) from exc

    if any(_uses_blocked_position_limit_import(node) for node in ast.walk(tree)):
        raise BotLoadError(
            f"{repo_relative(bot_path)} must hard-code POSITION_LIMITS inside the bot. "
            "Do not import position_limits from repo helpers; the submission bot must be standalone."
        )


@contextmanager
def standalone_bot_import_context(bot_path: Path) -> Iterator[None]:
    original_sys_path = list(sys.path)
    hidden_modules = {
        name: sys.modules.pop(name)
        for name in HIDDEN_MODULES
        if name in sys.modules
    }

    blocked_roots = {str(ROOT.resolve()), str(SCHEMAS_ROOT.resolve())}
    filtered_sys_path = []
    bot_dir = str(bot_path.parent.resolve())

    for entry in original_sys_path:
        try:
            resolved_entry = str(Path(entry or ".").resolve())
        except OSError:
            resolved_entry = entry
        if resolved_entry in blocked_roots:
            continue
        if resolved_entry == bot_dir:
            continue
        filtered_sys_path.append(entry)

    sys.path = [bot_dir, *filtered_sys_path]

    try:
        yield
    finally:
        sys.path = original_sys_path
        for name in HIDDEN_MODULES:
            sys.modules.pop(name, None)
        sys.modules.update(hidden_modules)


def load_trader_class(bot_path: Path):
    bot_path = Path(bot_path)
    ensure_bot_has_standalone_position_limits(bot_path)

    module_name = f"standalone_trader_{bot_path.stem}_{abs(hash(str(bot_path.resolve())))}"
    spec = importlib.util.spec_from_file_location(module_name, bot_path)
    if spec is None or spec.loader is None:
        raise BotLoadError(f"Could not import bot from {repo_relative(bot_path)}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module

    try:
        with standalone_bot_import_context(bot_path):
            spec.loader.exec_module(module)
    except ModuleNotFoundError as exc:
        if exc.name in HIDDEN_MODULES:
            raise BotLoadError(
                f"{repo_relative(bot_path)} must hard-code POSITION_LIMITS inside the bot. "
                "Do not import position_limits from repo helpers; the submission bot must be standalone."
            ) from exc
        raise BotLoadError(
            f"Could not import {repo_relative(bot_path)}: missing module {exc.name!r}."
        ) from exc
    except Exception:
        sys.modules.pop(module_name, None)
        raise

    if not hasattr(module, "Trader"):
        raise BotLoadError(f"{repo_relative(bot_path)} must define a Trader class")

    return module.Trader
