import keras_tuner as kt
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Flatten
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


def build_model(hp):
    model = Sequential()
    model.add(Flatten(input_shape=(32, 32, 3)))   

    for i in range(hp.Int("num_layers", 1, 4)):
        units = hp.Int(f"units_{i}", min_value=64, max_value=512, step=64)
        model.add(Dense(units, activation="relu"))
        model.add(BatchNormalization())
        model.add(Dropout(hp.Float(f"dropout_{i}", min_value=0.0, max_value=0.5, step=0.1)))   

    model.add(Dense(10, activation="softmax"))
    lr = hp.Float("learning_rate", min_value=1e-4, max_value=1e-2, sampling="log")
    model.compile(optimizer=Adam(learning_rate=lr), loss="categorical_crossentropy", metrics=["accuracy"])   
    return model


def get_tuner():
    return kt.RandomSearch(
        build_model,
        objective="val_accuracy",
        max_trials=10,
        executions_per_trial=2,
        directory="my_dir",
        project_name="cifar10_tuning"
    )