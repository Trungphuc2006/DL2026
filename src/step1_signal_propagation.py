"""Project 49, Step 1: signal propagation in a 30-layer MLP before any training.
Random inputs stand in for normalized images, so no dataset is needed."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

DEPTH, WIDTH = 30, 256  # 30 weight layers: 29 hidden + 1 output

class DeepMLP(nn.Module):
    def __init__(self, init, act):
        super().__init__()
        sizes = [784] + [WIDTH] * (DEPTH - 1) + [10]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.act = {"relu": torch.relu, "tanh": torch.tanh}[act]
        for layer in self.layers:
            w = layer.weight
            if init == "zero":
                nn.init.zeros_(w)
            elif init == "normal":
                nn.init.normal_(w, std=0.01)
            elif init == "xavier":
                nn.init.xavier_normal_(w)
            elif init == "kaiming":
                nn.init.kaiming_normal_(w, nonlinearity="relu")
            else:
                raise ValueError(init)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        self.activations = []
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
            self.activations.append(x)
        return self.layers[-1](x)

if __name__ == "__main__":
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, act in enumerate(["relu", "tanh"]):
        for init in ["zero", "normal", "xavier", "kaiming"]:
            torch.manual_seed(0)
            model = DeepMLP(init, act)
            x, y = torch.randn(512, 784), torch.randint(0, 10, (512,))
            F.cross_entropy(model(x), y).backward()
            a_var = [a.var().item() for a in model.activations]
            g_var = [l.weight.grad.var().item() for l in model.layers]
            print(f"{act:5s} {init:8s} act var L1={a_var[0]:.2e} L29={a_var[-1]:.2e} | "
                  f"grad var L1={g_var[0]:.2e} L30={g_var[-1]:.2e}")
            for ax, values, name in zip(axes[row], [a_var, g_var], ["activation", "weight-gradient"]):
                ax.plot(range(1, len(values) + 1), values, label=init)
                ax.set(title=f"{act}: {name} variance", xlabel="layer", yscale="symlog")
                ax.set_yscale("symlog", linthresh=1e-30)
                ax.legend()
    plt.tight_layout()
    plt.savefig("step1_variance.png", dpi=150)
