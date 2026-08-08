from __future__ import annotations

import numpy as np

from sci_common import causal_stance_phase_from_contacts


def online_phase_conditions(contact: np.ndarray) -> tuple[np.ndarray, list[str], dict[str, object]]:
    phase, meta = causal_stance_phase_from_contacts(contact[:, 0])
    trig = np.stack([np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)], axis=1).astype(np.float32)
    cond = np.concatenate([contact.astype(np.float32), phase[:, None], trig], axis=1)
    names = [
        "causal_stance_R",
        "causal_rear_contact_R",
        "causal_fore_contact_R",
        "causal_stance_phase",
        "causal_stance_phase_sin",
        "causal_stance_phase_cos",
    ]
    return cond, names, {**meta, "pipeline": "Online-Causal"}

