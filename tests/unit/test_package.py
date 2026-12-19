"""Проверка доступности установленного пакета."""


def test_package_import() -> None:
    import semantic_knowledge
    from semantic_knowledge.application import ApplicationService, PatchApplicationService
    from semantic_knowledge.application.service import (
        ApplicationService as RoutedApplicationService,
    )

    assert semantic_knowledge.__name__ == "semantic_knowledge"
    assert ApplicationService is RoutedApplicationService
    assert ApplicationService.__module__.endswith("application.service")
    assert PatchApplicationService.__module__.endswith("application.application_service")
