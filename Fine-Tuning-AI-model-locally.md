# Fine-Tuning AI model locally

This guide covers running the repository's LoRA sequence-classification demo
locally with Transformers, PEFT, Accelerate, and Evaluate.

## What the example does

`finetuneaimodel.py` loads `facebook/opt-125m` with a two-class
sequence-classification head, attaches LoRA adapters to the attention
projections, and trains on four synthetic sentiment examples. It runs three
epochs, reports accuracy, and saves the adapter files to
`my_local_lora_adapter/`.

This is a small learning example, not a production training recipe. Accuracy is
computed on the same four examples used for training, so it does not measure
generalization.

## Requirements

- Python 3.9 or newer
- Internet access on the first run to download the model and accuracy metric
- PyTorch installed for your operating system and hardware

The script enables 4-bit NF4 quantization through bitsandbytes when CUDA is
available. CPU and Apple Silicon (MPS) use standard weights and may need more
memory.

## Install

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install a PyTorch build for your platform using the
[PyTorch installation guide](https://pytorch.org/get-started/locally/), then
install the remaining dependencies:

```bash
python -m pip install transformers peft accelerate evaluate
```

For CUDA-based 4-bit quantization, also install bitsandbytes:

```bash
python -m pip install bitsandbytes
```

## Run

From the repository root:

```bash
python finetuneaimodel.py
```

The script prints the selected device, trainable-parameter count, loss for
each epoch, and final accuracy. The first run downloads the base model and
Evaluate's accuracy metric.

The `my_local_lora_adapter/` directory contains the adapter weights and
configuration, not a standalone copy of the base model. Load the adapter
together with the same base model when using it in another application.

## Customize

- Replace `texts` and `labels` with your own examples. Keep one label for each
  text; the demo uses `1` for positive and `0` for negative.
- Change `MODEL_ID` to a compatible sequence-classification model. Ensure its
  attention modules match the `q_proj` and `v_proj` names in `target_modules`.
- Adjust the LoRA configuration, batch size, learning rate, or number of epochs
  for experimentation.
- For meaningful evaluation, use a representative validation set separate
  from training data.

For larger models and datasets, check hardware memory requirements and
quantization compatibility before scaling up.
