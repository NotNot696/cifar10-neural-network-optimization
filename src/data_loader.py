import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras.utils import to_categorical


def load_and_preprocess_data():
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    X = np.concatenate([x_train, x_test])
    y = np.concatenate([y_train, y_test])

    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=6, stratify=y)

    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.2, random_state=6, stratify=y_train_val)

    y_train_cat = to_categorical(y_train, num_classes=10)
    y_val_cat = to_categorical(y_val, num_classes=10)
    y_test_cat = to_categorical(y_test, num_classes=10)

    return X_train, X_val, X_test, y_train_cat, y_val_cat, y_test_cat, y_test
