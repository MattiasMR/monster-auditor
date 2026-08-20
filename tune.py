"""Busca hiperparámetros con Optuna, mirando SOLO validation.

Ejemplos:
    python tune.py --task binary --trials 10 --epochs 12
    python tune.py --task flavor --trials 15 --epochs 15

El estudio queda en artifacts/optuna_<task>.db. Si se corta una instancia EC2,
ejecutar el mismo comando lo reanuda. Test no aparece en este archivo.
"""

import argparse
import json

from runtime import DEVICE_MODE, configure_tensorflow

import optuna
import tensorflow as tf
from sklearn.metrics import f1_score

from config import ARTIFACTS_DIR, SEED, TASKS
from train import compile_model, load_data, predictions

# 1. Callback que comunica cada época a Optuna

class ReportToOptuna(tf.keras.callbacks.Callback):
    def __init__(self, trial: optuna.Trial, metric: str):
        super().__init__()
        self.trial = trial
        self.metric = metric

    def on_epoch_end(self, epoch, logs=None):
        value = (logs or {}).get(self.metric)
        if value is None:
            return
        self.trial.report(float(value), epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()

# 2. Función objetivo: crea un modelo nuevo por trial

def objective(task: str, epochs: int, train, validation):
    def run(trial: optuna.Trial) -> float:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED + trial.number)
        filters = trial.suggest_categorical("filters", [8, 16, 24, 32])
        dropout = trial.suggest_float("dropout", 0.0, 0.4)
        learning_rate = trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True)
        model = compile_model(task, filters, dropout, learning_rate)
        metric = "val_pr_auc" if task == "binary" else "val_accuracy"
        model.fit(train, validation_data=validation, epochs=epochs, verbose=0,
                  callbacks=[ReportToOptuna(trial, metric)])
        labels, predicted, _ = predictions(model, validation, task == "binary")
        average = "binary" if task == "binary" else "macro"
        return float(f1_score(labels, predicted, average=average, zero_division=0))
    return run

# 3. Estudio persistente y escritura de mejores hiperparámetros

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default=DEVICE_MODE,
                        help="auto=GPU si existe, gpu=exige GPU, cpu=la fuerza")
    args = parser.parse_args()

    configure_tensorflow(tf)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    study = optuna.create_study(
        study_name=f"monster_{args.task}", direction="maximize",
        storage=f"sqlite:///{ARTIFACTS_DIR / f'optuna_{args.task}.db'}",
        load_if_exists=True,
        pruner=optuna.pruners.HyperbandPruner(min_resource=1, max_resource=args.epochs),
    )
    train = load_data(args.task, "train", True)
    validation = load_data(args.task, "validation", False)
    study.optimize(objective(args.task, args.epochs, train, validation), n_trials=args.trials)
    result = {"best_f1_validation": study.best_value, "best_params": study.best_params}
    output = ARTIFACTS_DIR / args.task / "best_params.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("Entrena el modelo final con esos parámetros. Test sigue cerrado.")


if __name__ == "__main__":
    main()
