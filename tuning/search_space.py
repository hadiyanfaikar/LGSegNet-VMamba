from typing import Dict, Any
import optuna


def sample_hyperparameters(trial: optuna.Trial, search_space: Dict[str, Any]) -> Dict[str, Any]:
    """Sample hyperparameters from YAML-defined Optuna search space."""
    sampled: Dict[str, Any] = {}
    for name, spec in search_space.items():
        ptype = spec["type"].lower()
        if ptype == "loguniform":
            sampled[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=True)
        elif ptype == "float":
            sampled[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]))
        elif ptype == "int":
            sampled[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        elif ptype == "categorical":
            sampled[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unsupported search space type '{ptype}' for '{name}'")
    return sampled
