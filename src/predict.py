# src/predict.py


def predict_sample(
        model,
        sample
):
    """
    Predict one or more samples.
    """

    prediction = model.predict(sample)

    return prediction