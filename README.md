PROJECT 49: SIGNAL PROPAGATION AND VARIANCE SCALING IN INITIALIZATION
Introduction to Deep Learning - Hanoi University of Science and Technology
Group: [number]    Members: [names and student IDs]

1. OVERVIEW
Compares Zero, Normal (std 0.01), Xavier and Kaiming initialization with
ReLU and tanh in deep networks without Batch Normalization.

2. REQUIREMENTS
Python [version], torch [version], torchvision [version],
matplotlib [version]. A GPU is strongly recommended for step 3.
Internet access is needed the first time, to download the datasets.

Install (from the project folder):
    pip install -r requirements.txt

3. FOLDERS
    src/        source code
    results/    outputs (CSV files, plots, console logs)

4. HOW TO RUN
Run from inside results/, so that outputs are saved there. Running a
script again overwrites its earlier outputs.

    cd results
    python ../src/step1_signal_propagation.py > step1_output.txt
    python ../src/step2_train_mnist.py
    python ../src/step3_train_cifar.py
    python ../src/step4_depth_and_hist.py

Datasets are downloaded to results/data/.

Step 3 was run on Google Colab with a GPU: upload the script, select a GPU
runtime, run "!python step3_train_cifar.py", then download
step3_results.csv before the session ends.

5. SCRIPTS AND OUTPUTS
step1_signal_propagation.py  30-layer MLP, variance at initialization
    -> step1_output.txt, step1_variance.png   (report section 4, Figure 1)
step2_train_mnist.py         30-layer MLP on MNIST, 10 epochs, 3 seeds
    -> step2_results.csv, step2_loss.png      (section 5.1, Figure 3)
step3_train_cifar.py         30-layer CNN on CIFAR-10, 20 epochs
    -> step3_results.csv                      (section 5.2)
    3 seeds for Xavier and Kaiming, 1 seed for Zero and Normal.
step4_depth_and_hist.py      Histograms and depth ablation (10/20/30/50)
    -> four step4_*_hist.png files            (section 4, Figure 2)
    -> step4_depth.csv                        (section 6)
    Imports the step 1 and step 2 scripts, so keep all file names.

6. SETTINGS
SGD, learning rate 0.01, momentum 0.9, batch size 128, no augmentation.
Results may differ slightly between machines and library versions.

7. EXTERNAL CODE AND ASSISTANCE
Libraries: PyTorch, torchvision, Matplotlib.
AI assistance: [state that an AI assistant (Claude) helped write the code
and documentation, and what your group checked or changed]