from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.sop import ResolutionStep
from app.swarm.sop_flow import _parse_actions_and_steps_payload, _steps_require_repair


def test_structured_resolution_steps_round_trip_without_repair() -> None:
    steps = [
        ResolutionStep(
            title="Identificar y filtrar tickets EBX-SAP en ServiceNow",
            system_or_transaction="ServiceNow",
            instructions="Ingresar con el usuario AMS y aplicar el filtro acordado para tickets EBX-SAP.",
            validations="Confirmar que la vista muestre tickets recientes e historicos relacionados con EBX-SAP.",
            expected_result="Se obtiene una vista consolidada de tickets EBX-SAP.",
        ),
        ResolutionStep(
            title="Revisar y priorizar tickets atrasados",
            system_or_transaction="ServiceNow",
            instructions="Ordenar por fecha de creacion o prioridad y clasificar los tickets abiertos.",
            validations="Validar criticidad con el coordinador AMS y documentar duplicados si existen.",
            expected_result="Existe una lista priorizada de tickets atrasados para atencion AMS.",
        ),
    ]

    payload = _parse_actions_and_steps_payload(steps)

    assert payload == [step.model_dump() for step in steps]
    assert _steps_require_repair(steps) is False


def test_fragmented_step_list_triggers_repair() -> None:
    steps = [
        ResolutionStep(
            title="Identificar tipo de solicitud y flujo (PT vs indirecto)",
            system_or_transaction="",
            instructions="",
            validations="",
            expected_result="",
        ),
        ResolutionStep(
            title="Revisar el ticket en ServiceNow",
            system_or_transaction="",
            instructions="Validar si corresponde a PT o material indirecto.",
            validations="",
            expected_result="",
        ),
        ResolutionStep(
            title="Validaciones:",
            system_or_transaction="",
            instructions="",
            validations="",
            expected_result="",
        ),
    ]

    assert _steps_require_repair(steps) is True
