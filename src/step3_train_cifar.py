"""Project 49, Step 3: 30-layer plain CNN (no BatchNorm) on CIFAR-10.
Self-contained. Results are saved after every epoch."""
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BATCH, LR = 20, 128, 0.01

def init_weights(m, init):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        if init == "zero":
            nn.init.zeros_(m.weight)
        elif init == "normal":
            nn.init.normal_(m.weight, std=0.01)
        elif init == "xavier":
            nn.init.xavier_normal_(m.weight)
        else:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.zeros_(m.bias)

def make_cnn(init, act):
    Act = {"relu": nn.ReLU, "tanh": nn.Tanh}[act]
    layers, c_in = [], 3
    for channels, depth in [(32, 9), (64, 10), (128, 10)]:  # 29 conv layers
        for i in range(depth):
            stride = 2 if i == 0 and channels > 32 else 1
            layers += [nn.Conv2d(c_in, channels, 3, stride, 1), Act()]
            c_in = channels
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10)]  # layer 30
    model = nn.Sequential(*layers)
    model.apply(lambda m: init_weights(m, init))
    return model

def load(train):
    ds = datasets.CIFAR10("data", train=train, download=True)
    x = torch.tensor(ds.data).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
    return (x - mean) / std, torch.tensor(ds.targets)

if __name__ == "__main__":
    print("device:", DEVICE)
    (xtr, ytr), (xte, yte) = load(True), load(False)
    with open("step3_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["activation", "init", "seed", "epoch", "train_loss", "test_acc"])
        for act in ["relu", "tanh"]:
            for init in ["zero", "normal", "xavier", "kaiming"]:
                # Zero and Normal are expected to fail, so one seed saves GPU time
                for seed in ([0] if init in ["zero", "normal"] else [0, 1, 2]):
                    torch.manual_seed(seed)
                    model = make_cnn(init, act).to(DEVICE)
                    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
                    for epoch in range(1, EPOCHS + 1):
                        total = 0.0
                        for idx in torch.randperm(len(xtr)).split(BATCH):
                            loss = F.cross_entropy(model(xtr[idx].to(DEVICE)), ytr[idx].to(DEVICE))
                            opt.zero_grad()
                            loss.backward()
                            opt.step()
                            total += loss.item() * len(idx)
                        with torch.no_grad():
                            correct = sum((model(a.to(DEVICE)).argmax(1).cpu() == b).sum().item()
                                          for a, b in zip(xte.split(500), yte.split(500)))
                        row = [act, init, seed, epoch, total / len(xtr), correct / len(yte)]
                        writer.writerow(row)
                        f.flush()
                        print(f"{act:5s} {init:8s} seed={seed} epoch={epoch:2d} "
                              f"loss={row[4]:.4f} test_acc={row[5]:.4f}")
