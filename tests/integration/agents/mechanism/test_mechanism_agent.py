"""Integration tests for the mechanism agent.

Hits real Anthropic and Open Targets APIs.
"""

from langchain_anthropic import ChatAnthropic

from indication_scout.agents.mechanism.mechanism_agent import (
    build_mechanism_agent,
    run_mechanism_agent,
)
from indication_scout.config import get_settings
from indication_scout.models.model_open_targets import MechanismOfAction
from indication_scout.services.llm import sampling_temperature, thinking_off

# Imatinib's mechanisms of action in Open Targets 26.12, in the order Open Targets lists them.
_IMATINIB_MECHANISMS = [
    MechanismOfAction(
        mechanism_of_action="Tyrosine-protein kinase ABL inhibitor",
        action_type="INHIBITOR",
        target_ids=["ENSG00000097007"],
        target_symbols=["ABL1"],
    ),
    MechanismOfAction(
        mechanism_of_action="Platelet-derived growth factor receptor beta inhibitor",
        action_type="INHIBITOR",
        target_ids=["ENSG00000113721"],
        target_symbols=["PDGFRB"],
    ),
    MechanismOfAction(
        mechanism_of_action="Stem cell growth factor receptor inhibitor",
        action_type="INHIBITOR",
        target_ids=["ENSG00000157404"],
        target_symbols=["KIT"],
    ),
    MechanismOfAction(
        mechanism_of_action="Bcr/Abl fusion protein inhibitor",
        action_type="INHIBITOR",
        target_ids=["ENSG00000097007", "ENSG00000186716"],
        target_symbols=["ABL1", "BCR"],
    ),
]


async def test_imatinib_mechanism_agent():
    """End-to-end on the configured model: imatinib's mechanisms and targets come from Open Targets, and every
    candidate names one of those targets and carries its own Open Targets disease ID."""
    model = get_settings().llm_model
    llm = ChatAnthropic(
        model=model,
        temperature=sampling_temperature(model),
        thinking=thinking_off(model),
        max_tokens=4096,
    )
    agent = build_mechanism_agent(llm)

    output = await run_mechanism_agent(
        agent,
        "imatinib",
        approved_indications=[
            "chronic myeloid leukemia",
            "gastrointestinal stromal tumor",
        ],
    )

    assert output.mechanisms_of_action == _IMATINIB_MECHANISMS
    assert output.drug_targets == {
        "ABL1": "ENSG00000097007",
        "PDGFRB": "ENSG00000113721",
        "KIT": "ENSG00000157404",
        "BCR": "ENSG00000186716",
    }
    for candidate in output.candidates:
        assert candidate.target_symbol in output.drug_targets, candidate
        assert candidate.disease_id, candidate
