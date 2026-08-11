from src.train import train_best_model
from src.evaluate import evaluate_and_save
from src.data_loader import load_and_preprocess_data
import matplotlib.pyplot as plt


def main():
    print("=" * 60)
    print("CIFAR-10 Optimization Project")
    print("=" * 60)

    X_train, X_val, X_test, y_train, y_val, y_test, _ = load_and_preprocess_data()

    model, history, best_hps = train_best_model()

    evaluate_and_save(model, X_train, y_train, X_val, y_val, X_test, y_test)

    plt.figure(figsize=(10, 6))
    plt.plot(history.history["loss"], label="Train loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("images/loss_plot.png", dpi=300, bbox_inches="tight")
    plt.show()

    print("Project completed successfuly!")


if __name__ == "__main__":
    main()