"""NVIDIA-style CNN"""
from tensorflow.keras import Sequential, layers
from tensorflow.keras.optimizers import Adam


def build_steering_model(learning_rate=0.00005):
    model = Sequential(name="steering_model")

    model.add(layers.Input(shape=(66, 200, 3)))

    model.add(layers.Conv2D(24, (5, 5), strides=(2, 2), activation="elu"))
    model.add(layers.Conv2D(36, (5, 5), strides=(2, 2), activation="elu"))
    model.add(layers.Conv2D(48, (5, 5), strides=(2, 2), activation="elu"))
    model.add(layers.Conv2D(64, (3, 3), activation="elu"))
    model.add(layers.Conv2D(64, (3, 3), activation="elu"))

    model.add(layers.Flatten())

    model.add(layers.Dense(100, activation="elu"))
    model.add(layers.Dense(50, activation="elu"))
    model.add(layers.Dense(10, activation="elu"))
    model.add(layers.Dense(1))

    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model
