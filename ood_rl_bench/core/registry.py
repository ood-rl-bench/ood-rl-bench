from __future__ import annotations
import inspect
from typing import Any, Callable, Dict, List, Optional, Type


class RegistryError(Exception):
    pass


class _RegistryStore:
    def __init__(self, category: str):
        self.category = category
        self._registry: Dict[str, Type] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        name: str,
        cls: Type,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if name in self._registry:
            raise RegistryError(
                f"'{name}' already registered in category '{self.category}'. "
                f"Existing: {self._registry[name]}, New: {cls}"
            )
        self._registry[name] = cls
        self._metadata[name] = metadata or {}

    def get(self, name: str) -> Type:
        if name not in self._registry:
            available = ", ".join(sorted(self._registry.keys()))
            raise RegistryError(
                f"'{name}' not found in category '{self.category}'. "
                f"Available: [{available}]"
            )
        return self._registry[name]

    def create(self, name: str, **kwargs) -> Any:
        cls = self.get(name)
        return cls(**kwargs)

    def list_registered(self) -> List[str]:
        return sorted(self._registry.keys())

    def get_metadata(self, name: str) -> Dict[str, Any]:
        if name not in self._metadata:
            raise RegistryError(f"'{name}' not found in '{self.category}'.")
        return self._metadata[name]


class Registry:
    _stores: Dict[str, _RegistryStore] = {}
    VALID_CATEGORIES = {"anomaly", "detector", "metric", "environment"}

    @classmethod
    def _get_store(cls, category: str) -> _RegistryStore:
        if category not in cls.VALID_CATEGORIES:
            raise RegistryError(
                f"Invalid category '{category}'. " f"Valid: {cls.VALID_CATEGORIES}"
            )
        if category not in cls._stores:
            cls._stores[category] = _RegistryStore(category)
        return cls._stores[category]

    @classmethod
    def register(
        cls,
        category: str,
        name: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Callable:
        def decorator(target_cls: Type) -> Type:
            store = cls._get_store(category)
            meta = metadata or {}
            if "description" not in meta and target_cls.__doc__:
                meta["description"] = inspect.cleandoc(target_cls.__doc__)
            store.register(name, target_cls, meta)
            target_cls._registry_name = name
            target_cls._registry_category = category
            return target_cls

        return decorator

    @classmethod
    def get(cls, category: str, name: str) -> Type:
        return cls._get_store(category).get(name)

    @classmethod
    def create(cls, category: str, name: str, **kwargs) -> Any:
        return cls._get_store(category).create(name, **kwargs)

    @classmethod
    def list_registered(cls, category: str) -> List[str]:
        return cls._get_store(category).list_registered()

    @classmethod
    def list_all(cls) -> Dict[str, List[str]]:
        return {
            cat: cls.list_registered(cat)
            for cat in sorted(cls.VALID_CATEGORIES)
            if cat in cls._stores
        }

    @classmethod
    def get_metadata(cls, category: str, name: str) -> Dict[str, Any]:
        return cls._get_store(category).get_metadata(name)

    @classmethod
    def reset(cls) -> None:
        cls._stores.clear()
