"""Project 49, Step 4: histograms at initialization and a depth ablation (MNIST MLP).
Keep step1_signal_propagation.py and step2_train_mnist.py in the same folder."""
import csv
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import step1_signal_propagation as s1
import step2_train_mnist as s2

INITS = ["zero", "normal", "xavier", "kaiming"]
LAYERS = [1, 15, 29]  # hidden layers to show

def histograms(act):
    fig_a, ax_a = plt.subplots(4, 3, figsize=(12, 10))
    fig_g, ax_g = plt.subplots(4, 3, figsize=(12, 10))
    for row, init in enumerate(INITS):
        torch.manual_seed(0)
        model = s1.DeepMLP(init, act)
        x, y = torch.randn(512, 784), torch.randint(0, 10, (512,))
        F.cross_entropy(model(x), y).backward()
        for col, n in enumerate(LAYERS):
            a = model.activations[n - 1].detach().flatten()
            g = model.layers[n - 1].weight.grad.flatten()
            for ax, v in [(ax_a[row, col], a), (ax_g[row, col], g)]:
                ax.hist(v.numpy(), bins=60)
                ax.set_title(f"{init}, layer {n}, var={v.var().item():.1e}", fontsize=9)
    for fig, name in [(fig_a, "activation"), (fig_g, "gradient")]:
        fig.suptitle(f"{act}: {name} histograms at initialization")
        fig.tight_layout()
        fig.savefig(f"step4_{act}_{name}_hist.png", dpi=150)
        plt.close(fig)

if __name__ == "__main__":
    for act in ["relu", "tanh"]:
        histograms(act)
    data = s2.load(True), s2.load(False)
    with open("step4_depth.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["depth", "activation", "init", "seed", "epoch", "train_loss", "test_acc"])
        for depth in [10, 20, 30, 50]:
            s1.DEPTH = depth
            for init in ["xavier", "kaiming"]:
                for seed in [0, 1, 2]:
                    print(f"--- depth={depth} ---")
                    for row in s2.run(init, "relu", seed, data):
                        writer.writerow((depth,) + row)
                    f.flush()
