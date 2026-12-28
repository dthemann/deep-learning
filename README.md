# Deep Learning with PyTorch: From Foundations to Frontier

An extensive, self-paced deep learning course delivered as eighteen lecture notebooks and six
shorter applied notebooks. Every notebook is a full lecture: long-form explanations in Markdown, the
mathematics derived step by step, and runnable PyTorch code for every concept, followed by
experiments, exercises with worked solutions, a summary and further reading.

The course starts from the mathematics and builds neural networks in pure NumPy before introducing
PyTorch, then progresses through modern computer vision, sequence models and Transformers, Hugging
Face fine-tuning, generative models (VAEs, GANs, diffusion), reinforcement learning, and finally the
engineering side: efficient training, deployment, interpretability and robustness, and a capstone.

The applied notebooks (18 to 23) take these methods to data the lecture notebooks do not cover,
tables, real time series and molecules, and add two skills that decide most projects: adapting a
pretrained model, and measuring the result with honest statistics.

## Contents

| # | Notebook | Part | Time |
|---|----------|------|------|
| 00 | [Course Overview and Setup](notebooks/00_course_overview_and_setup.ipynb) | I · Foundations | 45 min |
| 01 | [Mathematical Foundations](notebooks/01_mathematical_foundations.ipynb) | I · Foundations | 2 h |
| 02 | [Neural Networks from Scratch (NumPy)](notebooks/02_neural_networks_from_scratch.ipynb) | I · Foundations | 2 h |
| 03 | [Tensors and Autograd](notebooks/03_tensors_and_autograd.ipynb) | I · Foundations | 2 h |
| 04 | [Training Deep Networks: Optimization, Initialization, Normalization, Regularization](notebooks/04_training_deep_networks.ipynb) | II · Training | 2.5 h |
| 05 | [The PyTorch Workflow and Best Practices](notebooks/05_pytorch_workflow_and_best_practices.ipynb) | II · Training | 2 h |
| 06 | [Convolutional Neural Networks](notebooks/06_convolutional_neural_networks.ipynb) | III · Vision | 2.5 h |
| 07 | [Transfer Learning and Modern Vision](notebooks/07_transfer_learning_and_modern_vision.ipynb) | III · Vision | 2 h |
| 08 | [Sequence Models: RNNs, LSTMs and GRUs](notebooks/08_sequence_models_rnn_lstm.ipynb) | IV · Sequences and language | 2 h |
| 09 | [Attention and Transformers](notebooks/09_attention_and_transformers.ipynb) | IV · Sequences and language | 2.5 h |
| 10 | [NLP with Pretrained Transformers (Hugging Face)](notebooks/10_nlp_with_pretrained_transformers.ipynb) | IV · Sequences and language | 2 h |
| 11 | [Autoencoders and Variational Autoencoders](notebooks/11_autoencoders_and_vaes.ipynb) | V · Generative models | 2 h |
| 12 | [GANs and Diffusion Models](notebooks/12_gans_and_diffusion_models.ipynb) | V · Generative models | 2.5 h |
| 13 | [Reinforcement Learning](notebooks/13_reinforcement_learning.ipynb) | VI · Reinforcement learning | 2 h |
| 14 | [Efficient Training and Scaling](notebooks/14_efficient_training_and_scaling.ipynb) | VII · Engineering and practice | 2 h |
| 15 | [Deployment and Model Optimization](notebooks/15_deployment_and_model_optimization.ipynb) | VII · Engineering and practice | 2 h |
| 16 | [Interpretability, Robustness and Uncertainty](notebooks/16_interpretability_robustness_uncertainty.ipynb) | VII · Engineering and practice | 2 h |
| 17 | [Capstone Projects](notebooks/17_capstone_projects.ipynb) | VII · Engineering and practice | 1.5 h + project |
| 18 | [Tabular Deep Learning](notebooks/18_tabular_deep_learning.ipynb) | VIII · Applied deep learning and evaluation | 1 h |
| 19 | [Time-Series Forecasting on Real Data](notebooks/19_time_series_forecasting.ipynb) | VIII · Applied deep learning and evaluation | 1 h |
| 20 | [Graph Neural Networks for Molecules](notebooks/20_graph_neural_networks_for_molecules.ipynb) | VIII · Applied deep learning and evaluation | 1 h |
| 21 | [Fine-Tuning Playbook: From Full Fine-Tuning to LoRA](notebooks/21_fine_tuning_playbook.ipynb) | VIII · Applied deep learning and evaluation | 1 h |
| 22 | [Evaluation Metrics and Statistical Confidence](notebooks/22_evaluation_metrics_and_confidence.ipynb) | VIII · Applied deep learning and evaluation | 1 h |
| 23 | [Evaluating Generated Text and LLM Judges](notebooks/23_evaluating_generated_text.ipynb) | VIII · Applied deep learning and evaluation | 55 min |

Times are for reading and running the notebook; exercises take extra.

### Part VIII: the applied notebooks

Notebooks 18 to 23 can be read in any order once the notebooks they build on are covered, with one
exception: Notebook 23 builds on Notebook 22.

| # | Builds on | Data, downloaded on first use | Extra packages |
|---|-----------|-------------------------------|----------------|
| 18 | 04, 05 | Adult census income (UCI) | optional: `tabicl` or `tabpfn` |
| 19 | 04, 05; 09 helps | Monthly antidiabetic drug sales in Australia (`a10`); ETTh1 electricity transformer data | `statsmodels` (one baseline is skipped without it); optional: `chronos-forecasting` |
| 20 | 04, 05; 06 helps | ESOL water solubility of 1,128 molecules | `rdkit` (required) |
| 21 | 09, 10 | Three novels by Jane Austen; Tiny Shakespeare | none (one optional cell uses `peft` and `transformers`) |
| 22 | 04, 05 | Adult census income; the digits bundled with scikit-learn | none |
| 23 | 10, 22 | SummEval expert ratings and published GPT-4 judge outputs | optional: `openai` |

Two packages are not part of the course environment. Install them once:

```bash
pip install rdkit statsmodels
```

The data files total about 30 MB. They are fetched from public GitHub repositories
(`jbrownlee/Datasets`, `selva86/datasets`, `zhouhaoyi/ETDataset`, `deepchem/deepchem`,
`nltk/nltk_data`, `karpathy/char-rnn`, `nlpyang/geval`) and are not part of this repository; each
keeps its own license. If a download fails, the notebook says so and continues with a small built-in
stand-in, so every cell still runs, but the numbers then differ from the text.

Optional cells are marked as such. They load a pretrained model (TabICL or TabPFN, Chronos,
DistilGPT-2) or send one request to a judge model through an OpenAI-compatible endpoint, and they
report a missing package or a failed download instead of stopping the notebook.

These notebooks were written as the practicals of the *Deep Learning Visual Lab*, an interactive
four-week companion course to this repository. Where their text mentions "Unit N" or "the Visual
Lab", it refers to that course, which is not part of this repository. The notebooks are complete
without it.

## Setup

Requirements: [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Miniforge, about
10 GB of disk space (packages plus datasets), and optionally an NVIDIA GPU with a driver that
supports CUDA 12.

```bash
# GPU (NVIDIA) environment
conda env create -f environment.yml
conda activate dl-course
python -m ipykernel install --user --name dl-course --display-name "Python (dl-course)"
jupyter lab
```

Without an NVIDIA GPU (Windows, Linux or macOS) use the smaller CPU variant:

```bash
conda env create -f environment-cpu.yml
conda activate dl-course-cpu
```

Then open `notebooks/00_course_overview_and_setup.ipynb`. It checks the installation, reports the
GPU, and explains the conventions used in the course.

PyTorch itself is installed through pip from the official PyTorch wheel index (the PyTorch team no
longer publishes conda packages). The comments at the top of `environment.yml` explain how to pick a
different CUDA build.

## How the notebooks work

- **Read in order.** Later notebooks assume the vocabulary of the earlier ones, although each one is
  self-contained in code (it defines the helpers it needs) so you can open any of them directly.
- **`FAST_RUN`.** Every notebook has a `FAST_RUN` flag in its setup cell. With `FAST_RUN = True` all
  training budgets shrink so that the whole notebook runs in a few minutes on a laptop CPU. Set it to
  `False` (the default) for the full experiments, which take roughly 5 to 20 minutes on a mid-range GPU.
- **Data.** Datasets download automatically into the `data/` folder the first time they are used
  (MNIST, FashionMNIST, CIFAR-10, Tiny Shakespeare, small Hugging Face datasets and models).
  Notebooks that need a download fall back to built-in data when they are offline.
  Notebooks 18 to 23 fetch small public files from GitHub in the same way (see Part VIII above).
- **Exercises.** Each notebook ends with graded exercises and fully worked solutions. Try the
  exercise before opening the solution cell.
- **Reproducibility.** All notebooks seed Python, NumPy and PyTorch. GPU kernels are still not
  bit-for-bit deterministic by default; Notebook 05 explains the remaining sources of randomness.

## Suggested schedules

**Eight weeks (intensive, about 8 hours per week):**

| Week | Notebooks |
|------|-----------|
| 1 | 00, 01, 02 |
| 2 | 03, 04 |
| 3 | 05, 06 |
| 4 | 07, 08 |
| 5 | 09, 10 |
| 6 | 11, 12 |
| 7 | 13, 14, 15 |
| 8 | 16, 17 and capstone project |

**Sixteen weeks (one notebook per week, capstone in the last two weeks).**

Notebooks 18 to 23 are not part of these schedules. Each takes about an hour plus exercises. They fit
as two further weeks at any point after Notebook 10: 18, 19 and 20 in one week, 21, 22 and 23 in the
other.

## Troubleshooting

- `torch.cuda.is_available()` returns `False`: update the NVIDIA driver, confirm that `pip show torch`
  reports a `+cu126` version, and that you activated the `dl-course` environment before starting Jupyter.
- `CUDA out of memory`: reduce the batch size in the notebook's configuration cell or set `FAST_RUN = True`.
- DataLoader hangs on Windows: keep `num_workers=0` (the default in every notebook).
- A Hugging Face model or dataset does not download: the notebook prints a message and uses the
  built-in fallback; check the proxy settings or set `HF_HOME` to a writable folder.
- The kernel dies while training: usually memory; restart the kernel, set `FAST_RUN = True`, and run
  the cells again in order.

## How the notebooks were verified

Every notebook was executed top to bottom with `FAST_RUN = True` on a CPU-only machine
(PyTorch 2.14, transformers 5.x, gymnasium 1.x) and completed without errors; the fast runs take
between ten seconds and about three and a half minutes per notebook. The full-budget runs
(`FAST_RUN = False`) were not executed on a GPU during preparation, so treat the quoted full-run
accuracies as expectations rather than measurements. Each notebook was also independently reviewed
for mathematical correctness, code correctness and references after it was written.

Notebooks 18 to 23 were added in December 2026 and checked separately. Each was executed top to
bottom with `FAST_RUN = True` on a CPU-only machine (Python 3.13, PyTorch 2.15, scikit-learn 1.9,
RDKit 2026.09, statsmodels 0.15) and completed without errors; these fast runs take between six
seconds and about two and a half minutes. They were not executed with the full budget, on a GPU, or
with the PyTorch 2.14 that the environment files pin, and their optional cells were not executed.
The eight download addresses were tested and returned the files used in these runs. The commentary
in these notebooks describes the results of the fast runs: with the full budget the numbers will
differ, and close comparisons may change their order. They did not go through the independent
review described above.

## Layout

```
deep-learning-course/
  README.md
  environment.yml        # conda environment, CUDA build of PyTorch
  environment-cpu.yml    # CPU-only variant
  data/                  # created automatically, datasets download here
  notebooks/             # the eighteen lecture notebooks (00-17) and six applied notebooks (18-23)
```
