# main.py

from src.data_loader import load_data

from src.preprocessing import (
    clean_data,
    encode_feature,
    scale_feature,
    split_data
)

from src.model import build_model

from src.train import train_model

from src.evaluate import evaluate_model

from src.predict import predict_sample

from src.utilis import (
    save_model,
    print_prediction
)

from config import MODEL_PATH


def main():

    # ---------------------------------
    # Load Dataset
    # ---------------------------------

    df = load_data()

    # ---------------------------------
    # Clean Dataset
    # ---------------------------------

    df = clean_data(df)

    # ---------------------------------
    # Encode Categorical Features
    # ---------------------------------

    df = encode_feature(df)

    # ---------------------------------
    # Scale Features
    # ---------------------------------

    X, y = scale_feature(df)

    # ---------------------------------
    # Split Dataset
    # ---------------------------------

    X_train, X_test, y_train, y_test = split_data(
        X,
        y
    )

    # ---------------------------------
    # Build Model
    # ---------------------------------


    model = build_model(
        input_shape=X_train.shape[1]
    )

    # ---------------------------------
    # Train Model
    # ---------------------------------

    history = train_model(
        model,
        X_train,
        y_train
    )

    # ---------------------------------
    # Evaluate Model
    # ---------------------------------

    evaluate_model(
        model,
        X_test,
        y_test
    )

    # ---------------------------------
    # Predict First Sample
    # ---------------------------------

    sample = X_test[:1]

    prediction = predict_sample(
        model,
        sample
    )

    print_prediction(prediction)

    # ---------------------------------
    # Save Model
    # ---------------------------------

    save_model(
        model,
        MODEL_PATH
    )


if __name__ == "__main__":
    main()