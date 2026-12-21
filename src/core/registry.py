"""Auto-discovery Plugin and Execution Mode Registry (INV-05)."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from pathlib import Path
from typing import Type

from src.core.canonical_models import PluginSpec
from src.core.game_spec import GameSpec
from src.strategies.base import BasePlugin


class PluginRegistry:
    """Discovers and manages Core 2 plugins across built-in and custom drop-in packages."""

    def __init__(self) -> None:
        self._plugins: dict[str, Type[BasePlugin]] = {}

    def register(self, plugin_cls: Type[BasePlugin]) -> Type[BasePlugin]:
        if not inspect.isclass(plugin_cls) or not issubclass(plugin_cls, BasePlugin):
            raise TypeError(f"Expected BasePlugin subclass, got {plugin_cls!r}")
        spec = getattr(plugin_cls, "spec", None)
        if not isinstance(spec, PluginSpec):
            raise ValueError(f"Plugin class {plugin_cls.__name__} must define class attribute `spec: PluginSpec`.")
        self._plugins[spec.plugin_id] = plugin_cls
        return plugin_cls

    def get(self, plugin_id: str) -> Type[BasePlugin]:
        if plugin_id not in self._plugins:
            raise KeyError(f"Unknown plugin_id: '{plugin_id}'. Registered: {sorted(self._plugins)}")
        return self._plugins[plugin_id]

    def instantiate(self, plugin_id: str) -> BasePlugin:
        return self.get(plugin_id)()

    def list_specs(self) -> list[PluginSpec]:
        return [cls.spec for _, cls in sorted(self._plugins.items())]

    def plugin_ids(self) -> list[str]:
        return sorted(self._plugins.keys())

    def check_capabilities(self, plugin_id: str, game: GameSpec) -> tuple[bool, list[str]]:
        instance = self.instantiate(plugin_id)
        missing = instance.missing_capabilities(game)
        return (len(missing) == 0, missing)

    def discover(
        self,
        package_names: tuple[str, ...] = (
            "src.strategies.plugins",
            "src.strategies.custom",
        ),
        include_private: bool = True,
    ) -> list[str]:
        """Auto-discover all concrete BasePlugin subclasses in target packages."""
        discovered: list[str] = []
        for pkg_name in package_names:
            try:
                pkg = importlib.import_module(pkg_name)
            except ImportError:
                continue
            pkg_paths = getattr(pkg, "__path__", None)
            if not pkg_paths:
                continue
            for mod_info in pkgutil.iter_modules(pkg_paths):
                if mod_info.name == "__init__":
                    continue
                if not include_private and mod_info.name.startswith("_"):
                    continue
                full_name = f"{pkg_name}.{mod_info.name}"
                module = importlib.import_module(full_name)
                for _, obj in inspect.getmembers(module, inspect.isclass):
                    if (
                        obj.__module__ == full_name
                        and issubclass(obj, BasePlugin)
                        and not inspect.isabstract(obj)
                        and isinstance(getattr(obj, "spec", None), PluginSpec)
                    ):
                        self.register(obj)
                        discovered.append(obj.spec.plugin_id)
        return sorted(set(discovered))

    def discover_directory(self, directory: str | Path, package_prefix: str = "src.strategies.custom") -> list[str]:
        """Discover newly dropped-in plugins from a filesystem directory."""
        importlib.invalidate_caches()
        return self.discover(package_names=(package_prefix,), include_private=True)


class ModeRegistry:
    """Registry for pluggable execution modes (MODE_A..MODE_E and custom modes)."""

    def __init__(self) -> None:
        self._modes: dict[str, type] = {}

    def register(self, mode_cls: type) -> type:
        mode_id = getattr(mode_cls, "mode_id", None)
        if not mode_id:
            raise ValueError(f"Mode class {mode_cls.__name__} must define `mode_id: str`.")
        self._modes[mode_id] = mode_cls
        return mode_cls

    def get(self, mode_id: str) -> type:
        if mode_id not in self._modes:
            raise KeyError(f"Unknown mode_id: '{mode_id}'. Registered: {sorted(self._modes)}")
        return self._modes[mode_id]

    def list_modes(self) -> list[str]:
        return sorted(self._modes.keys())


GLOBAL_PLUGIN_REGISTRY = PluginRegistry()
GLOBAL_MODE_REGISTRY = ModeRegistry()


def register_plugin(cls: Type[BasePlugin]) -> Type[BasePlugin]:
    """Class decorator registering a plugin into GLOBAL_PLUGIN_REGISTRY."""
    return GLOBAL_PLUGIN_REGISTRY.register(cls)


def register_mode(cls: type) -> type:
    """Class decorator registering an execution mode into GLOBAL_MODE_REGISTRY."""
    return GLOBAL_MODE_REGISTRY.register(cls)
