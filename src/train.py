from config import EPOCHS, BATCH_SIZE


def train_model(
        model,
        X_train,
        y_train
):
    # Train the neural network
    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    return history