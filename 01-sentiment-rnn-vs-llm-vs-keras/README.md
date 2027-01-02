# 1: Sentiment Analysis and Text Classification

This project compares three ways to classify text: a recurrent neural network (RNN) written from scratch in NumPy, a small pre-trained language model (Qwen2-0.5B), and a TensorFlow Keras classifier. It includes a Streamlit app for trying the RNN in a browser and a completed notebook covering all four parts.

| I want to... | Go to |
| --- | --- |
| Try the app | [Install the app](#install-the-app), then [First use](#first-use) |
| Read the results without installing anything | Open [RNN_Transformers_SLM_TF&Keras.html](RNN_Transformers_SLM_TF%26Keras.html) in a browser |
| Re-run every experiment | [Run the completed notebook](#run-the-completed-notebook) |

## Contents

- [Streamlit showcase](#streamlit-showcase)
- [Purpose and workflow](#purpose-and-workflow)
- [Features](#features)
- [Requirements](#requirements)
- [Installation on a fresh computer](#installation-on-a-fresh-computer)
- [Existing development workspace](#existing-development-workspace)
- [Start the app](#start-the-app)
- [First use](#first-use)
- [App controls and behavior](#app-controls-and-behavior)
- [Run the completed notebook](#run-the-completed-notebook)
- [Results](#results)
- [Example workflows](#example-workflows)
- [Saving, exporting, and destructive actions](#saving-exporting-and-destructive-actions)
- [Supported inputs and limitations](#supported-inputs-and-limitations)
- [Architecture](#architecture)
- [Project tree](#project-tree)
- [Troubleshooting](#troubleshooting)
- [Development and verification](#development-and-verification)
- [Publishing and maintenance](#publishing-and-maintenance)

## Streamlit showcase

Part I of the project asks for a simple Streamlit interface to test the RNN. The app trains the network, accepts a sentence, and shows **Positive** or **Negative**.

| Positive result | Negative result |
| --- | --- |
| ![App showing Positive for "this is not bad"](Streamlit_run/Streamlit_run/screenshots/streamlit-positive-prediction.png) | ![App showing Negative for "this is not good"](Streamlit_run/Streamlit_run/screenshots/streamlit-negative-prediction.png) |
| *Input: "this is not bad". Displayed result: Positive.* | *Input: "this is not good". Displayed result: Negative.* |

> **These examples show negation.** "Not" reverses the sentiment of the word after it. "this is not good" is one of the training phrases, while "this is not bad" appears only in the test phrases. The app recognizes just 18 words, so sentences made of other words give unreliable results. See [Supported inputs](#supported-inputs-and-limitations).

## Purpose and workflow

The project explores what you gain and lose by building a model from scratch, prompting a pre-trained one, or training with a standard framework.

| Project part | Requirement | Where it is implemented |
| --- | --- | --- |
| I | NumPy RNN, one-hot encoding, unknown-word token | [App script](Streamlit_run/Streamlit_run/EnhancedRNNSentimentAnalysis.py) and completed notebook |
| I | Streamlit interface | [App script](Streamlit_run/Streamlit_run/EnhancedRNNSentimentAnalysis.py) |
| II | Few-shot sentiment prediction with Qwen2-0.5B, compared with the RNN | [Completed notebook](RNN_Transformers_SLM_TF%26Keras.ipynb) |
| III | Binary Keras classifier for IMDb reviews | Completed notebook |
| IV | Neutral sentiment class for the RNN and Qwen | Completed notebook |
| IV | Four-tag Stack Overflow classifier in Keras | Completed notebook |

The usual workflow is to start the app, test short phrases, and then use the notebook to see how the approaches compare on real reviews.

## Features

- **RNN from scratch.** The forward pass, backpropagation through time, gradient clipping, and weight updates are written directly in NumPy.
- **Unknown-word handling.** Any word outside the vocabulary maps to `<UNK>`, so new words do not crash the app.
- **Interactive predictions.** The app shows a label for your sentence and the accuracy on 20 built-in test phrases.
- **Model comparison.** The notebook scores the RNN, Qwen, and Keras on the same 80 IMDb reviews, with accuracy, macro F1, and inference time.
- **Extended tasks.** The notebook adds a neutral class and predicts `csharp`, `java`, `javascript`, or `python` for programming questions.

## Requirements

The app and the notebook have very different needs. Install only what you plan to use.

| | Streamlit app | Completed notebook |
| --- | --- | --- |
| Python | Tested with 3.13.5 | Tested with 3.13.5 |
| Packages | Streamlit, NumPy, tqdm | Jupyter, NumPy, pandas, scikit-learn, Matplotlib, PyTorch, Transformers, TensorFlow |
| Network | Package installation only | Package installation, plus datasets and model on first run |
| Data downloads | None | IMDb (84 MB), Stack Overflow (6 MB), Qwen2-0.5B (about 1 GB) |
| Graphics card | Not used | Optional. Qwen uses CUDA if PyTorch detects it, otherwise the CPU |
| Accounts or API keys | None | None required by the code |

The project was tested on Windows 11 only. The Python code has no Windows-specific calls, but macOS and Linux have not been tested.

## Installation on a fresh computer

These commands use **Windows PowerShell**. They call Python inside the virtual environment directly, so you do not need to activate it.

1. Install [Python](https://www.python.org/downloads/) 3.13.
2. Copy or download this project folder.
3. Open PowerShell in the folder that contains this README.

### Install the app

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install streamlit numpy tqdm
```

### Install the notebook dependencies

Skip this step if you only want the app. These are the versions used to run the notebook successfully:

```powershell
.\.venv\Scripts\python.exe -m pip install notebook==7.3.2 nbconvert==7.16.6 ipykernel==6.29.5 numpy==2.1.3 pandas==2.2.3 scikit-learn==1.6.1 matplotlib==3.10.0 torch==2.10.0 transformers==4.57.6 tensorflow==2.22.1
```

Then register the kernel name stored in the notebook:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name sentiment-project --display-name "Python (Sentiment Project)"
```

This replaces any existing kernel with the same name for your user account.

## Existing development workspace

The original development computer already has a working environment outside this project. It is not included when you copy the folder. Replace the placeholder below with its location.

```powershell
& "<environment folder>\Scripts\python.exe" -m streamlit run ".\Streamlit_run\Streamlit_run\EnhancedRNNSentimentAnalysis.py" --server.headless true
```

For other commands in this README, replace `.\.venv\Scripts\python.exe` with `& "<environment folder>\Scripts\python.exe"`. HTML export also needs the Anaconda templates. Set this first, in the same terminal:

```powershell
$env:JUPYTER_PATH = "$env:USERPROFILE\anaconda3\share\jupyter"
```

The environment inherits packages from that computer's Anaconda installation. Windows cleanup tools can delete files in the temporary folder. If that happens, follow the fresh installation steps.

## Start the app

Run this from the folder that contains this README:

```powershell
.\.venv\Scripts\python.exe -m streamlit run ".\Streamlit_run\Streamlit_run\EnhancedRNNSentimentAnalysis.py" --server.headless true --server.address localhost
```

Open <http://localhost:8501>. If that port is busy, use the address printed in the terminal. Press **Ctrl+C** in the terminal to stop the app.

| Option | Effect |
| --- | --- |
| `--server.headless true` | Does not open a browser automatically |
| `--server.address localhost` | Accepts connections from this computer only. Without it, other devices on your network may be able to connect |
| `--server.port 8502` | Uses a specific port |

The app is inside two folders with the same name, `Streamlit_run\Streamlit_run`. Keep both in the path.

## First use

1. Start the app and open it in your browser.
2. Wait for training to finish. The terminal shows a progress bar up to `300/300`.
3. In **Enter a sentence to analyze:**, replace the default text with `this is very good`.
4. Click **Predict Sentiment**.
5. Wait for the model to retrain. **Prediction:** should show **Positive**.
6. Repeat with `i am not happy`. It should show **Negative**.

These phrases come from the app's built-in synthetic training data. To try phrases it was not trained on, use `this is not bad` (expected: Positive) or `this is very bad` (expected: Negative), which are in its test set.

## App controls and behavior

| Interface label | What it does |
| --- | --- |
| **Enter a sentence to analyze:** | Accepts your text. The default is `a bloody bad movie` |
| **Predict Sentiment** | Retrains the model, then classifies the text |
| **Prediction:** | Shows Positive or Negative. The box is green for both, so read the text rather than the color |
| **Model Test Accuracy:** | Shows accuracy on the 20 built-in phrases, not confidence in your prediction |

- **Every interaction retrains the model.** Streamlit runs the whole script again, including training. Changing the text also triggers this and clears the previous result until you click the button.
- **Results can change between clicks.** No random seed is set, so each training run starts with different weights.
- **Blank input is handled.** The result box shows "Enter a sentence to analyze."

There are no settings in the interface. To change training, edit the `RNN(...)` call in the [app script](Streamlit_run/Streamlit_run/EnhancedRNNSentimentAnalysis.py). The current values are 64 hidden units, a learning rate of 0.02, and 300 epochs.

## Run the completed notebook

Complete [Install the notebook dependencies](#install-the-notebook-dependencies) first, then run:

```powershell
.\.venv\Scripts\python.exe -m notebook "RNN_Transformers_SLM_TF&Keras.ipynb"
```

Select the **Python (Sentiment Project)** kernel and choose **Run > Run All Cells**. A full run took under three minutes on the development computer with all data already downloaded. The first run takes longer because of the downloads.

| Environment variable | Purpose | Default |
| --- | --- | --- |
| `SENTIMENT_DATA_DIR` | Folder for the dataset archives | `%TEMP%\sentiment-project-data` if it exists, otherwise `.cache\sentiment-project` in your user folder |
| `SENTIMENT_QWEN_MODEL` | Path to an existing Qwen2-0.5B copy, or a Hugging Face model ID | A `Qwen2-0.5B` folder inside the data folder if present, otherwise `Qwen/Qwen2-0.5B` from Hugging Face |

Set a variable before starting Jupyter, in the same terminal:

```powershell
$env:SENTIMENT_DATA_DIR = "D:\sentiment-data"
```

## Results

These accuracies are saved in the completed notebook. A full re-run on the development computer produced the same values.

| Model and task | Test set | Accuracy |
| --- | --- | --- |
| NumPy RNN, short phrases | 20 synthetic phrases | 100.00% |
| NumPy RNN, binary sentiment | 80 IMDb reviews | 63.75% |
| Qwen2-0.5B, binary sentiment | Same 80 reviews | 81.25% |
| Keras, binary sentiment | Same 80 reviews | 87.50% |
| Keras, binary sentiment | 25,000 IMDb reviews | 85.02% |
| NumPy RNN, three sentiments | 54 examples | 61.11% |
| Qwen2-0.5B, three sentiments | Same 54 examples | 62.96% |
| Keras, Stack Overflow tags | 8,000 questions | 83.10% |

Compare models only when they share a test set. The 80-review and 54-example sets are small, so minor differences between models may be chance. The models also differ in training data and in how much of each review they read. In the three-sentiment test, the 18 neutral examples were written for this project.

## Example workflows

**Demonstrate negation in the app.** Enter `this is good`, then `this is not good`. The expected results are Positive and Negative. This shows the network using word order and context, not just one keyword.

**Demonstrate the unknown-word limit.** Click **Predict Sentiment** several times with `an extraordinary movie`. The label may change, because the model sees only unknown words and retrains each time.

**Compare models on real reviews.** Open [RNN_Transformers_SLM_TF&Keras.html](RNN_Transformers_SLM_TF%26Keras.html) and go to "Final comparison and recommendations". It shows the accuracy and speed of all three approaches on the same reviews.

**Classify your own programming question.** Run the notebook, then add a cell at the end:

```python
question = ["How do I merge two pandas data frames?"]
scores = stack_model(tf.constant(question), training=False).numpy()
print(STACK_TAGS[scores.argmax(axis=1)[0]])
```

The answer is always one of the four supported tags, even for an unrelated question.

## Saving, exporting, and destructive actions

- **The app saves nothing.** Inputs, predictions, and trained weights are lost when the script reruns or stops. There is no export or restore feature.
- **The notebook does not save trained models.** It keeps only downloaded archives and the outputs you save in the notebook.
- **Saving after a re-run replaces the stored results.** Copy `RNN_Transformers_SLM_TF&Keras.ipynb` first if you want to keep them.

To refresh the HTML copy from the outputs saved in the notebook, run the command below. It overwrites `RNN_Transformers_SLM_TF&Keras.html`.

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to html "RNN_Transformers_SLM_TF&Keras.ipynb"
```

## Supported inputs and limitations

The app accepts English text separated by spaces and ignores letter case. It recognizes only these 18 words:

> all, am, and, at, bad, earlier, good, happy, i, is, not, now, or, right, sad, this, very, was

Everything else becomes `<UNK>`. To measure the effect, the app's model was trained 30 times with different random seeds:

| Input | Positive | Negative | Explanation |
| --- | --- | --- | --- |
| `this is very good` | 30 | 0 | Known words, training phrase |
| `this is not bad` | 30 | 0 | Known words, test phrase |
| `a bloody bad movie` | 0 | 30 | One known sentiment word, `bad` |
| `an extraordinary movie` | 12 | 18 | All words unknown |
| `a pathetic movie` | 12 | 18 | Identical to the previous input for the model |
| `good!` | 13 | 17 | Punctuation makes `good!` an unknown word |
| `i am very happy right now` | 5 | 25 | Usually wrong, even though every word is known |

Other limitations:

- **Accuracy is measured on easy phrases.** The test phrases use the same small vocabulary as the training data. A score of 100% does not mean the app can judge real movie reviews.
- **Two classes only.** The app always chooses Positive or Negative for non-blank text. The neutral class exists only in the notebook.
- **No confidence score.** The app does not show how certain a prediction is.
- **Long reviews are shortened in the notebook.** The RNN reads up to 80 words, Qwen up to 160 tokens per review, and Keras up to 180 tokens.

## Architecture

The app is a single script that runs from top to bottom on every interaction:

```mermaid
flowchart LR
    A[Built-in phrases] --> B[Vocabulary and one-hot encoding]
    B --> C[Train RNN for 300 epochs]
    C --> D[Score 20 test phrases]
    D --> E[Display Streamlit page]
    E -->|Edit text or click button| A
    E -->|Button clicked| F[Encode text and show label]
```

Each word updates a 64-value hidden state. The final hidden state produces two scores, and the higher score sets the label.

The completed notebook is independent of the app and has its own RNN implementation:

```mermaid
flowchart TD
    I[IMDb reviews] --> R[NumPy RNN]
    I --> Q[Qwen2-0.5B, few-shot]
    I --> K[Keras binary classifier]
    N[Neutral statements] --> R
    N --> Q
    S[Stack Overflow questions] --> T[Keras tag classifier]
    R --> C[Comparison tables and charts]
    Q --> C
    K --> C
    T --> C
```

Both Keras models use text vectorization, an embedding layer, dropout, global average pooling, and a dense output layer.

## Project tree

```text
.
├── README.md
├── RNN_Transformers_SLM_TF&Keras.ipynb      Completed notebook with saved outputs
├── RNN_Transformers_SLM_TF&Keras.html       Browser-readable copy of the notebook
└── Streamlit_run/
    └── Streamlit_run/
        ├── EnhancedRNNSentimentAnalysis.py      Streamlit app
        ├── Streamlit command structure.txt      Short instructions for running the app
        └── screenshots/
            ├── streamlit-negative-prediction.png
            └── streamlit-positive-prediction.png
```

## Troubleshooting

| Problem | Cause and solution |
| --- | --- |
| `No module named streamlit` | A different Python is running. Use the full `.\.venv\Scripts\python.exe` path shown above |
| `File does not exist` when starting the app | Run the command from the folder containing this README, and include both `Streamlit_run` folders in the path |
| The browser cannot connect | Check that the terminal is still running and use the address it prints |
| Port 8501 is in use | Another copy may be running. Stop it, or add `--server.port 8502` |
| The app pauses after each action | It is retraining. Wait for `300/300` in the terminal |
| The same sentence gives different labels | This is expected, especially with unknown words. See [limitations](#supported-inputs-and-limitations) |
| ``Jupyter command `jupyter-nbconvert` not found`` | Use `python -m nbconvert` instead of `python -m jupyter nbconvert` |
| `No template sub-directory with name 'lab' found` | The environment cannot find Jupyter's export templates. On the original computer, set `JUPYTER_PATH` as shown in [Existing development workspace](#existing-development-workspace) |
| Jupyter reports a missing `sentiment-project` kernel | Run the kernel registration command, or choose another kernel that has the required packages |
| A dataset or model download fails | Check access to `ai.stanford.edu`, `storage.googleapis.com`, and `huggingface.co`, then run the cell again |

## Development and verification

The project has no automated test suite. Use these checks after making changes.

| Check | Needs internet | Success looks like |
| --- | --- | --- |
| App, manual | No | [First use](#first-use) gives the expected labels |
| Full notebook | First run only | Finishes without an error |

Check that a running app responds. The expected output is `ok`:

```powershell
(Invoke-WebRequest -UseBasicParsing http://localhost:8501/_stcore/health).Content
```

Run the whole notebook without changing the original. The result is written to your temporary folder:

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute "RNN_Transformers_SLM_TF&Keras.ipynb" --output-dir "$env:TEMP" --output sentiment_check.ipynb
```

The notebook contains internal checks that stop execution if shapes, probabilities, or totals are inconsistent.

## Publishing and maintenance

**Before publishing the folder:**

- Exclude `.venv/`, `.ipynb_checkpoints/`, `aclImdb/`, and downloaded models or archives.
- Keep the `LICENSE` file at the top of the repository. It covers this project under the MIT License.

**When making changes:**

- Update the vocabulary list and limitation table if you change the app's training phrases.
- Re-run the full notebook after upgrading packages, then refresh the HTML copy and the results table.
- Crop terminal output and personal paths out of new screenshots, and store them in `Streamlit_run/Streamlit_run/screenshots/`.

**Sources.** This project began as university coursework. The RNN is based on the [Neural Network Zoo](https://github.com/CallMeTwitch/Neural-Network-Zoo/blob/main/RecurrentNeuralNetwork.py) project. The Keras part follows the [TensorFlow text classification tutorial](https://www.tensorflow.org/tutorials/keras/text_classification). The final cell of the notebook names course files that are not included here.
