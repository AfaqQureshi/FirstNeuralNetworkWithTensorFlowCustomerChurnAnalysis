# src/utils.py

import tensorflow as tf


def save_model(
        model,
        path
):
    """
    Save trained model.
    """

    model.save(path)

    print("\nModel saved successfully.")


def load_saved_model(path):
    """
    Load trained model.
    """

    model = tf.keras.models.load_model(path)

    return model


def print_prediction(prediction):

    probability = prediction[0][0]

    print("\nPrediction Probability")

    print("----------------------")

    print(f"{probability:.4f}")

    if probability >= 0.5:

        print("Prediction : Customer Will Churn")

    else:

        print("Prediction : Customer Will Stay")