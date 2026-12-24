"""Project 49, Step 2: train the 30-layer MLP on MNIST.
Keep step1_signal_propagation.py in the same folder."""
import csv
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets
from step1_signal_propagation import DeepMLP

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BATCH, LR = 10, 128, 0.01
SEEDS = [0, 1, 2]  # use [0, 1, 2] for the final report

def load(train):
    ds = datasets.MNIST("data", train=train, download=True)
    x = (ds.data.float().div(255).sub(0.1307).div(0.3081)).flatten(1)
    return x.to(DEVICE), ds.targets.to(DEVICE)

def run(init, act, seed, data):
    (xtr, ytr), (xte, yte) = data
    torch.manual_seed(seed)
    model = DeepMLP(init, act).to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    history = []
    for epoch in range(1, EPOCHS + 1):
        total = 0.0
        for idx in torch.randperm(len(xtr), device=DEVICE).split(BATCH):
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        with torch.no_grad():
            acc = (model(xte).argmax(1) == yte).float().mean().item()
        history.append((act, init, seed, epoch, total / len(xtr), acc))
        print(f"{act:5s} {init:8s} seed={seed} epoch={epoch:2d} "
              f"loss={total / len(xtr):.4f} test_acc={acc:.4f}")
    return history

if __name__ == "__main__":
    data = load(True), load(False)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, act in zip(axes, ["relu", "tanh"]):
        for init in ["zero", "normal", "xavier", "kaiming"]:
            for seed in SEEDS:
                h = run(init, act, seed, data)
                rows += h
                if seed == SEEDS[0]:
                    ax.plot([r[3] for r in h], [r[4] for r in h], label=init)
        ax.set(title=f"{act}: training loss", xlabel="epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig("step2_loss.png", dpi=150)
    with open("step2_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["activation", "init", "seed", "epoch", "train_loss", "test_acc"])
        writer.writerows(rows)
