# PromptRegistry — версионируемые шаблоны

## Назначение

`semantic_knowledge.llm.PromptRegistry` собирает `LLMRequest` для порта `LLMGateway`, не зная ни OpenAI, ни `FakeLLMGateway`. Слой промптов не вызывает модель, не пишет в DOT и не выполняет семантическую валидацию ответа. Действующие поля `LLMRequest` из [LLM-контрактов](llm-contracts.md#3-унифицированный-интерфейс-llmgateway) сохранены.

Шаблоны поставляются вместе с Python-пакетом в `src/semantic_knowledge/llm/prompts/`. Файлы `.system.txt` содержат правила операции и плейсхолдер `$schema_json`, файлы `.user.txt` — пояснение границ данных и `$payload_json`. Манифест `manifest.json` задаёт имена файлов, `version`, обязательные переменные и при необходимости статические поля пользовательского JSON. Исходный текст и подграф **никогда не форматируются** в системное сообщение: они сериализуются через `json.dumps(ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)` в отдельный `LLMMessage(role='user')`.

## Операции и переменные

| Операция | Обязательные входные переменные | Добавляется из манифеста | Назначение |
|---|---|---|---|
| `intent.classify` | `text` | `mode: "automatic"` | Различает `QUESTION`, `UPDATE`, `INGEST`, `CLARIFICATION_REQUIRED`, `UNKNOWN` |
| `knowledge.extract` | `text` | — | Извлекает кандидатов сущностей и связей, подтверждённых исходным текстом; `source_ref` остаётся локальной метаинформацией приложения |
| `answer.generate` | `question`, `context` | — | Отвечает строго по релевантному подграфу `context` |
| `changes.explain` | `base_revision`, `saved_revision`, `applied_changes` | — | Поясняет только действительно применённые и сохранённые изменения |

`text` и `question` должны быть непустыми строками. `source_ref` назначается и сохраняется приложением, но не отправляется провайдеру LLM. Для ответа `context` должен быть JSON-объектом; его содержимое **передаёт вызывающий `SubgraphSelector`**, а не реестр, который не выбирает подграф. Ревизии — неотрицательные целые числа с `saved_revision >= base_revision`; `applied_changes` — массив. Пустые фрагменты знаний и отсутствие изменений допустимы в данных, но прикладной код по LLM-контракту может обработать такие случаи без вызова модели.

`response_schema` и `params` обязательны для `build_request`. Схему соответствующей операции передаёт вызывающий компонент (схемы хранятся в `docs/llm/schemas/`); `PromptRegistry` валидирует её как JSON Schema 2020-12 и добавляет в **системную** инструкцию. При этом сама схема сохраняется без изменения в `LLMRequest.response_schema`, чтобы `generate_structured` мог выполнить независимую проверку ответа. В OpenAI-адаптере добавлена совместимая оптимизация: если канонический текст схемы уже находится в системном сообщении `PromptRegistry`, адаптер не дублирует её. Ручные `LLMRequest` без схемы в сообщениях по-прежнему получают системную инструкцию со схемой автоматически. Версия `contract_version: "1"` описывает **структуру JSON-ответа**, `prompt_version` — **текстовую версию шаблона** (`"3"` для `knowledge.extract`, `"2"` для `intent.classify` и `changes.explain`, `"1"` для `answer.generate`); они не равны ревизии графа.

## Использование

```python
import json
from pathlib import Path

from semantic_knowledge.llm import (
    LLMSettings, PromptRegistry, create_llm_gateway, generate_structured,
)

settings = LLMSettings.from_env()
registry = PromptRegistry()
response_schema = json.loads(
    Path("docs/llm/schemas/intent-decision.schema.json").read_text(encoding="utf-8")
)
request = registry.build_request(
    "intent.classify",
    variables={"text": "Кто создал компанию «Север»?"},
    response_schema=response_schema,
    params=settings.generation_params(),
)
# request.messages -> (LLMMessage(role="system", ...), LLMMessage(role="user", ...))
# request.prompt_version -> "2"

# Для тестов настройте подготовленный ответ FakeLLMGateway.
# Вызов: generate_structured(create_llm_gateway(settings), request)
```

Для сборки сообщений отдельно от `LLMRequest` есть `registry.render(operation, variables=..., response_schema=...)` — он возвращает `RenderedPrompt(operation, prompt_version, messages)`. `get(operation)` выдаёт описание шаблона; `operations` содержит все поддерживаемые операции. `templates_dir=Path(...)` позволяет выбрать другой комплект файлов, например временный каталог в тестах. При отсутствии этого аргумента ресурсы доступны и после установки **wheel**, без зависимости от текущего рабочего каталога. Реестр читает **снимок** содержимого при создании, поэтому изменения файлов применяются после создания нового экземпляра `PromptRegistry`.

Схемы из `docs/llm/schemas` остаются внешним, явно передаваемым аргументом, а не неявно читаются по относительному пути из установленного wheel. Для внешнего запуска компонента предоставьте JSON Schema как объект из собственного источника/пакета.

## Изменение версии и тестирование

1. Отредактируйте соответствующий `.system.txt` и/или `.user.txt`. Данные пользователя подставляются исключительно через `$payload_json` **в пользовательский** шаблон. Системный шаблон может содержать только `$schema_json`. Другие плейсхолдеры в этих файлах запрещены; `$$` означает буквальный символ `$`.
2. При изменении смысла промпта увеличьте `version` этой операции в `manifest.json` (например, `"1"` → `"2"`), обновите контрольные примеры/ожидания. Версию записывают в `LLMRequest.prompt_version`, что позволяет соотносить ответы с шаблоном при тестировании.
3. При добавлении новых переменных обновите `required_variables` в манифесте и тесты вызывающей операции, **не меняя транспорт/адаптер провайдера**. Обязательные поля текущих четырёх контрактов удалять нельзя. Не добавляйте в шаблоны API-ключи и конфиденциальные фикстуры.
4. Выполните `PYTHONPATH=src python -m pytest tests/unit/test_prompt_registry.py` и общий `PYTHONPATH=src python -m pytest`.

Неправильная версия, отсутствующий файл, неизвестная операция, лишняя/отсутствующая переменная, неизвестный плейсхолдер, JSON-несериализуемое значение вызывают `PromptTemplateError` (потомок `LLMConfigurationError`, код `PROMPT_TEMPLATE_ERROR`). Неверная JSON-схема вызывает `LLMConfigurationError`. Значения пользовательского текста не включаются в текст исключений.

**Границы безопасности:** сериализация и раздельные роли снижают риск подмены системных инструкций, но сами по себе не устраняют prompt injection. `SemanticExtractor`, `AnswerGenerator`, `ChangeExplainer` и валидаторы обязаны независимо проверять факты, цитаты, ссылки, изменения и допустимость сохранения — как определено в `llm-contracts.md`.
