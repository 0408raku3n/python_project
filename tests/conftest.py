import pytest

from semantic_knowledge.application.service import ApplicationService
from semantic_knowledge.graph.patch_applier import PatchApplier
from semantic_knowledge.graph.patch_planner import PatchPlanner
from semantic_knowledge.graph.subgraph_selector import SubgraphSelector
from semantic_knowledge.llm import (
    AnswerGenerator,
    ChangeExplainer,
    FakeLLMGateway,
    GenerationParams,
    IntentClassifier,
    PromptRegistry,
    SemanticExtractor,
)


@pytest.fixture
def make_application():
    def create() -> tuple[FakeLLMGateway, ApplicationService]:
        gateway = FakeLLMGateway()
        registry = PromptRegistry()
        params = GenerationParams(model="fake", max_output_tokens=4096)
        return gateway, ApplicationService(
            classifier=IntentClassifier(gateway, registry, params),
            selector=SubgraphSelector(),
            answer_generator=AnswerGenerator(gateway, registry, params),
            change_explainer=ChangeExplainer(gateway, registry, params),
            extractor=SemanticExtractor(gateway, registry, params),
            planner=PatchPlanner(),
            applier=PatchApplier(),
        )

    return create
