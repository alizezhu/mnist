import argparse

import torch
import matplotlib.pyplot as plt

from model import MNISTNet
from train import get_data_loaders, evaluate
import torch.nn as nn


def show_predictions(model, loader, device, n=16):
    model.eval()
    images, labels = next(iter(loader))
    images, labels = images[:n].to(device), labels[:n]

    with torch.no_grad():
        preds = model(images).argmax(dim=1).cpu()

    fig, axes = plt.subplots(2, n // 2, figsize=(n, 5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].cpu().squeeze(), cmap="gray")
        color = "green" if preds[i] == labels[i] else "red"
        ax.set_title(f"pred={preds[i]}  true={labels[i]}", color=color, fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("predictions.png", dpi=100)
    print("Prediction grid saved to predictions.png")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained MNIST model")
    parser.add_argument("--weights", default="best_model.pth", help="Path to model weights")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader = get_data_loaders(batch_size=64)

    model = MNISTNet().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    print(f"Loaded weights from {args.weights}")

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}  |  Test Accuracy: {test_acc*100:.2f}%")

    show_predictions(model, test_loader, device)


if __name__ == "__main__":
    main()
