"""Версионированные шаблоны промптов без зависимости от LLM-провайдера.

Инструкции читаются из текстовых ресурсов, а исходный текст/подграф/журнал
сериализуются в отдельное пользовательское JSON-сообщение. Данные никогда
не интерполируются внутрь system template.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from string import Template
from types import MappingProxyType
from typing import cast

from jsonschema import Draft202012Validator, SchemaError

from .errors import LLMConfigurationError, PromptTemplateError
from .gateway import GenerationParams, LLMMessage, LLMRequest, OperationName

_REQUIRED_BY_CONTRACT: dict[str, frozenset[str]] = {
    "intent.classify": frozenset(("text",)),
    "knowledge.extract": frozenset(("source_ref", "text")),
    "answer.generate": frozenset(("question", "context")),
    "changes.explain": frozenset(("base_revision", "saved_revision", "applied_changes")),
}
_OPERATIONS = frozenset(_REQUIRED_BY_CONTRACT)
_VARIABLE_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
_VERSION = re.compile(r"[1-9][0-9]*(?:\.[0-9]+)*\Z")


@dataclass(frozen=True)
class PromptDefinition:
    """Данные одного промпта; версия независима от версии JSON-контракта."""

    operation: OperationName
    version: str
    required_variables: tuple[str, ...]
    system_template: str
    user_template: str
    static_payload: Mapping[str, object]


@dataclass(frozen=True)
class RenderedPrompt:
    operation: OperationName
    prompt_version: str
    messages: tuple[LLMMessage, ...]


class PromptRegistry:
    """Читает снимок шаблонов при инициализации, не выполняя вызовов LLM.

    Если ``templates_dir`` не задан, использует ресурсы установленного пакета.
    Для применения отредактированных шаблонов создайте новый PromptRegistry.
    """

    def __init__(self, templates_dir: Path | None = None) -> None:
        root = (
            Path(templates_dir)
            if templates_dir is not None
            else files("semantic_knowledge.llm").joinpath("prompts")
        )
        try:
            manifest = json.loads(root.joinpath("manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PromptTemplateError("Не удалось прочитать manifest.json промптов") from exc
        if not isinstance(manifest, dict) or set(manifest) != {"manifest_version", "prompts"}:
            raise PromptTemplateError("Некорректная структура manifest.json промптов")
        if manifest["manifest_version"] != "1":
            raise PromptTemplateError("Неподдерживаемая версия манифеста промптов")
        specs = manifest["prompts"]
        if not isinstance(specs, dict) or set(specs) != _OPERATIONS:
            raise PromptTemplateError("Манифест должен описывать четыре операции LLM")
        self._definitions: dict[str, PromptDefinition] = {}
        for operation, spec in specs.items():
            self._definitions[operation] = self._load_definition(root, operation, spec)

    @property
    def operations(self) -> tuple[str, ...]:
        """Имена операций в стабильном порядке."""
        return tuple(sorted(self._definitions))

    def get(self, operation: OperationName) -> PromptDefinition:
        """Вернуть неизменяемую в пределах жизненного цикла реестра спецификацию."""
        try:
            return self._definitions[operation]
        except (KeyError, TypeError) as exc:
            raise PromptTemplateError("Неизвестная операция промпта") from exc

    def render(
        self,
        operation: OperationName,
        *,
        variables: Mapping[str, object],
        response_schema: Mapping[str, object],
    ) -> RenderedPrompt:
        """Подготовить system + user, не смешивая инструкции с пользовательским текстом."""
        definition = self.get(operation)
        if not isinstance(variables, Mapping) or not all(
            isinstance(key, str) and _VARIABLE_NAME.fullmatch(key) for key in variables
        ):
            raise PromptTemplateError("Переменные промпта должны иметь строковые имена")
        required = set(definition.required_variables)
        provided = set(variables)
        if missing := (required - provided):
            raise PromptTemplateError(
                "Отсутствуют переменные промпта: " + ", ".join(sorted(missing))
            )
        if extra := (provided - required):
            raise PromptTemplateError("Неожиданные переменные промпта: " + ", ".join(sorted(extra)))
        self._validate_input_fields(operation, variables)

        if not isinstance(response_schema, Mapping) or not response_schema:
            raise LLMConfigurationError("Не указана JSON-схема ответа LLM")
        try:
            Draft202012Validator.check_schema(response_schema)
        except SchemaError as exc:
            raise LLMConfigurationError("Некорректная JSON-схема промпта") from exc

        payload = dict(definition.static_payload)
        payload.update(variables)
        schema_json = self._as_json(response_schema, "JSON-схема ответа")
        payload_json = self._as_json(payload, "Данные промпта")
        try:
            system_text = Template(definition.system_template).substitute(
                schema_json=schema_json
            )
            user_text = Template(definition.user_template).substitute(
                payload_json=payload_json
            )
        except (ValueError, KeyError) as exc:
            raise PromptTemplateError("Некорректный плейсхолдер в шаблоне промпта") from exc
        return RenderedPrompt(
            operation=operation,
            prompt_version=definition.version,
            messages=(LLMMessage("system", system_text), LLMMessage("user", user_text)),
        )

    def build_request(
        self,
        operation: OperationName,
        *,
        variables: Mapping[str, object],
        response_schema: Mapping[str, object],
        params: GenerationParams,
    ) -> LLMRequest:
        """Собрать готовый LLMRequest для любого LLMGateway без API-specific кода."""
        rendered = self.render(
            operation, variables=variables, response_schema=response_schema
        )
        return LLMRequest(
            operation=rendered.operation,
            messages=rendered.messages,
            response_schema=response_schema,
            params=params,
            prompt_version=rendered.prompt_version,
        )

    @staticmethod
    def _as_json(value: object, label: str) -> str:
        try:
            return json.dumps(
                value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise PromptTemplateError(f"{label}: данные не сериализуются в JSON") from exc

    @staticmethod
    def _validate_input_fields(operation: str, variables: Mapping[str, object]) -> None:
        for field in ("text", "source_ref", "question"):
            if field not in variables:
                continue
            value = variables[field]
            if not isinstance(value, str) or not value.strip():
                raise PromptTemplateError(f"Переменная {field} должна быть непустой строкой")
        if operation == "answer.generate" and not isinstance(variables["context"], Mapping):
            raise PromptTemplateError("Контекст подграфа должен быть JSON-объектом")
        if operation == "changes.explain":
            base_revision = variables["base_revision"]
            saved_revision = variables["saved_revision"]
            if (
                isinstance(base_revision, bool)
                or not isinstance(base_revision, int)
                or base_revision < 0
            ):
                raise PromptTemplateError(
                    "Переменная base_revision должна быть целым неотрицательным"
                )
            if (
                isinstance(saved_revision, bool)
                or not isinstance(saved_revision, int)
                or saved_revision < 0
            ):
                raise PromptTemplateError(
                    "Переменная saved_revision должна быть целым неотрицательным"
                )
            if saved_revision < base_revision:
                raise PromptTemplateError("saved_revision не может быть меньше base_revision")
            if not isinstance(variables["applied_changes"], list):
                raise PromptTemplateError("applied_changes должен быть JSON-массивом")

    @staticmethod
    def _load_definition(root: Traversable, operation: str, spec: object) -> PromptDefinition:
        if not isinstance(spec, dict):
            raise PromptTemplateError(f"Неверное описание промпта {operation}")
        mandatory = {"version", "system_file", "user_file", "required_variables"}
        if not mandatory <= set(spec) or set(spec) - mandatory - {"static_payload"}:
            raise PromptTemplateError(f"Неверные поля описания промпта {operation}")
        version = spec["version"]
        if not isinstance(version, str) or not _VERSION.fullmatch(version):
            raise PromptTemplateError(f"Неверная версия промпта {operation}")
        required = spec["required_variables"]
        if (
            not isinstance(required, list)
            or not required
            or any(not isinstance(name, str) or not _VARIABLE_NAME.fullmatch(name)
                   for name in required)
            or len(required) != len(set(required))
        ):
            raise PromptTemplateError(f"Некорректный список обязательных переменных: {operation}")
        static_payload = spec.get("static_payload", {})
        if not _REQUIRED_BY_CONTRACT[operation] <= set(required):
            raise PromptTemplateError(f"Отсутствуют переменные контракта {operation}")
        if (
            not isinstance(static_payload, dict)
            or any(
                not isinstance(key, str) or not _VARIABLE_NAME.fullmatch(key)
                for key in static_payload
            )
            or set(static_payload) & set(required)
        ):
            raise PromptTemplateError(f"Недопустимые статические данные промпта {operation}")
        if operation == "intent.classify" and static_payload.get("mode") != "automatic":
            raise PromptTemplateError("intent.classify должен передавать mode=automatic")
        # Нельзя разрешать переходы к произвольным файлам вне prompts/.
        texts: list[str] = []
        for key in ("system_file", "user_file"):
            filename = spec[key]
            if (
                not isinstance(filename, str)
                or filename in ("", ".", "..")
                or Path(filename).name != filename
                or "\\" in filename
                or not filename.endswith(".txt")
            ):
                raise PromptTemplateError(f"Недопустимый путь шаблона {operation}")
            try:
                content = root.joinpath(filename).read_text(encoding="utf-8")
            except (OSError, ValueError) as exc:
                raise PromptTemplateError(f"Не удалось прочитать шаблон {operation}") from exc
            if not content.strip():
                raise PromptTemplateError(f"Пустой шаблон промпта {operation}")
            texts.append(content)
        # В системном сообщении разрешена ТОЛЬКО схема, в пользовательском —
        # ТОЛЬКО JSON payload. Даже ошибочный файл не сможет повысить данные
        # до системных инструкций через механизм шаблонов.
        for content, allowed in zip(texts, ("schema_json", "payload_json"), strict=True):
            template = Template(content)
            placeholders = [
                match.group("named") or match.group("braced")
                for match in Template.pattern.finditer(content)
                if match.group("named") or match.group("braced")
            ]
            try:
                template.substitute({allowed: "__VALID__"})
            except (KeyError, ValueError) as exc:
                raise PromptTemplateError(f"Некорректная переменная шаблона {operation}") from exc
            if placeholders != [allowed]:
                raise PromptTemplateError(
                    f"Шаблон {operation} должен использовать ${allowed} ровно один раз"
                )
        return PromptDefinition(
            operation=cast(OperationName, operation),
            version=version,
            required_variables=tuple(required),
            system_template=texts[0],
            user_template=texts[1],
            static_payload=MappingProxyType(static_payload),
        )
