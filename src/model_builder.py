from tensorflow.keras.layers import (
    BatchNormalization,
    Concatenate,
    Dense,
    Dropout,
    Flatten,
    Input,
)
from tensorflow.keras.models import Model, Sequential


def build_deep_model():
    model = Sequential([
        Flatten(input_shape=(32, 32, 3)),
        Dense(512, activation="relu"),
        BatchNormalization(),
        Dropout(0.2),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.2),
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.2),
        Dense(64, activation="relu"),
        BatchNormalization(),
        Dropout(0.2),
        Dense(10, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def build_wide_deep_model():
    input_layer = Input(shape=(32, 32, 3))
    flattened = Flatten()(input_layer)

    wide = Dense(1024, activation="relu")(flattened)
    wide = BatchNormalization()(wide)
    wide = Dropout(0.3)(wide)

    deep = Dense(512, activation="relu")(flattened)
    deep = BatchNormalization()(deep)
    deep = Dropout(0.2)(deep)
    deep = Dense(256, activation="relu")(deep)
    deep = BatchNormalization()(deep)
    deep = Dropout(0.2)(deep)
    deep = Dense(128, activation="relu")(deep)
    deep = BatchNormalization()(deep)
    deep = Dropout(0.2)(deep)

    concat = Concatenate()([wide, deep])
    output = Dense(10, activation="softmax")(concat)

    model = Model(inputs=input_layer, outputs=output)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model
    