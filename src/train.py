import time

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.data_loader import load_and_preprocess_data
from src.tuner import get_tuner


def train_best_model():
    X_train, X_val, X_test, y_train, y_val, y_test, _ = load_and_preprocess_data()

    tuner = get_tuner()
    print(" Starting hyperparameter search...")
    start = time.time()
    tuner.search(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=128, verbose=1)
    end = time.time()
    print(f" Optimization time: {end - start:.2f} seconds")

    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]   
    print(" Best hyperparameters found:")
    print(f"Learning rate: {best_hps.get('learning_rate')}")     
    print(f"Number of layers: {best_hps.get('num_layers')}")
    for i in range(best_hps.get('num_layers')):
        print(f"Layer {i+1} units: {best_hps.get(f'units_{i}')}")
        print(f"Layer {i+1} dropout: {best_hps.get(f'dropout_{i}')}")

    model = tuner.hypermodel.build(best_hps)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint("best_model_deep.keras", monitor="val_accuracy", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3, min_lr=1e-7, verbose=1)
    ]

    print("\n Training final model...")
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=128,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )

    with open("outputs/best_hyperparameters.txt", "w") as f:
        f.write(f"Learning rate: {best_hps.get('learning_rate')}\n")
        f.write(f"Number of layers: {best_hps.get('num_layers')}\n")
        for i in range(best_hps.get('num_layers')):
            f.write(f"Layer {i+1} units: {best_hps.get(f'units_{i}')}\n")
            f.write(f"Layer {i+1} dropout: {best_hps.get(f'dropout_{i}')}\n")

    return model, history, best_hps