from tabnanny import verbose

from keras.src.metrics import accuracy


def evaluate_model(
        model,
        X_test,
        y_test
):
    # evaluate the trained model
     loss,accuracy = model.evaluate(
         X_test,
         y_test,
         verbose=0
     )


     print("\nEvaluation")

     print("----------------")

     print(f"Loss     : {loss:.4f}")

     print(f"Accuracy : {accuracy:.4f}")

     return loss, accuracy