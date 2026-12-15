"""
Text-to-Stimulation Inverse Mapping Module (Simulated Receiver Encoding)
Maps decoded semantic tokens to non-invasive brain stimulation (TMS / tDCS)
configurations targeting language and cognitive cortical regions, aligned with
Sections 4.2 and 5.3 of B2B_Project_Paper.pdf.
"""

from dataclasses import dataclass, asdict
import json


@dataclass
class StimulationProtocol:
    word: str
    semantic_category: str
    target_region: str
    brodmann_area: str
    eeg_10_20_site: str
    modality: str
    frequency_hz: float
    intensity: str
    pulses_or_duration: str
    rationale: str


# Mapping semantic categories to cortical language/sensory hubs (Section 5.2)
CATEGORY_PROTOCOLS = {
    "concrete_visual": {
        "words": {"apple", "car", "panda", "tree", "phone", "bread", "milk", "rice", "vegetable", "teeth"},
        "target_region": "Wernicke's Area & Ventral Visual Association Cortex",
        "brodmann_area": "BA 22 / BA 19",
        "eeg_10_20_site": "T7 / P7",
        "modality": "TMS (Focal rTMS)",
        "frequency_hz": 10.0,
        "intensity": "90% Resting Motor Threshold (RMT)",
        "pulses_or_duration": "20 pulses (2.0 s train)",
        "rationale": "High spatial precision TMS targets lexical-semantic comprehension and visual object representation."
    },
    "motor_action": {
        "words": {"dance", "travel", "subway", "sleep"},
        "target_region": "Broca's Area & Left Premotor Cortex",
        "brodmann_area": "BA 44/45 / BA 6",
        "eeg_10_20_site": "F7 / FC5",
        "modality": "TMS (Single/Paired-Pulse)",
        "frequency_hz": 5.0,
        "intensity": "85% Resting Motor Threshold (RMT)",
        "pulses_or_duration": "15 pulses (3.0 s train)",
        "rationale": "Focal magnetic stimulation modulates articulatory and motor-planning networks."
    },
    "abstract_cognitive": {
        "words": {"brain", "friend", "home", "school", "bank", "bookstore", "China", "coffee", "music"},
        "target_region": "Left Dorsolateral Prefrontal Cortex (DLPFC) & Wernicke's Area",
        "brodmann_area": "BA 9/46 & BA 22",
        "eeg_10_20_site": "F3 / T7",
        "modality": "tDCS-Primed TMS",
        "frequency_hz": 10.0,
        "intensity": "1.5 mA anodal tDCS priming + 80% RMT TMS",
        "pulses_or_duration": "10 min priming / 10-pulse burst",
        "rationale": "Combines broad cortical excitability priming (tDCS) with targeted semantic delivery (TMS)."
    }
}


def encode_word_to_stimulation(predicted_word: str) -> StimulationProtocol:
    """Convert a decoded semantic word into a simulated NIBS protocol."""
    token = predicted_word.strip()
    for category, spec in CATEGORY_PROTOCOLS.items():
        if token in spec["words"]:
            return StimulationProtocol(
                word=token,
                semantic_category=category,
                target_region=spec["target_region"],
                brodmann_area=spec["brodmann_area"],
                eeg_10_20_site=spec["eeg_10_20_site"],
                modality=spec["modality"],
                frequency_hz=spec["frequency_hz"],
                intensity=spec["intensity"],
                pulses_or_duration=spec["pulses_or_duration"],
                rationale=spec["rationale"],
            )

    return StimulationProtocol(
        word=token,
        semantic_category="general_lexical",
        target_region="Wernicke's Area",
        brodmann_area="BA 22",
        eeg_10_20_site="T7",
        modality="tDCS (Anodal)",
        frequency_hz=0.0,
        intensity="1.5 mA",
        pulses_or_duration="15 minutes",
        rationale="Default broad lexical comprehension modulation.",
    )


if __name__ == "__main__":
    sample_predictions = ["brain", "apple", "dance", "coffee"]
    encoded_packet = [asdict(encode_word_to_stimulation(w)) for w in sample_predictions]
    print(json.dumps(encoded_packet, indent=2))