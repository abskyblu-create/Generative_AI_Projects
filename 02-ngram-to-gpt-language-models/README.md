# 2: Language Models, from N-grams to GPT

This project builds language models of increasing complexity: bigram counts, 3-gram and 7-gram models, small neural networks, and a GPT-style Transformer written in PyTorch. The n-gram models generate names one character at a time. The Transformer generates French text one token at a time.

**Main result:** with six characters of context, the counting model gets worse (test loss 2.546) while the neural network gets better (2.063, the best in this project).

## Notebooks

Read them in this order. All of them open directly on GitHub with saved outputs.

| # | Notebook | What it covers |
| --- | --- | --- |
| 1 | [Bigrams_part1.ipynb](Bigrams_part1.ipynb) ([HTML](html/Bigrams_part1.html)) | Bigram model from a count table: sampling, likelihood, smoothing |
| 2 | [Bigrams_part2.ipynb](Bigrams_part2.ipynb) ([HTML](html/Bigrams_part2.html)) | The same bigram model as a one-layer neural network |
| 3 | [Part1_Counting_3gram_7gram.ipynb](Part1_Counting_3gram_7gram.ipynb) | Counting extended to 3-grams and 7-grams, with analysis |
| 4 | [Part2_Neural_3gram_7gram.ipynb](Part2_Neural_3gram_7gram.ipynb) | Linear and MLP models with 3-grams and 7-grams, with analysis |
| 5 | [GPTFromScratch.ipynb](GPTFromScratch.ipynb) | Transformer training and a Gradio text-completion interface |

Download the HTML files to view them in a browser; GitHub shows only their source.

## Results

Loss is the average negative log-likelihood per character, so lower is better. Notebooks 3 and 4 use the same split of 29,494 unique names: 80% train, 10% validation, 10% test.

| Model | Context | Train loss | Validation loss | Test loss | Size |
| --- | --- | --- | --- | --- | --- |
| Count, 2-gram | 1 character | 2.453 | 2.457 | 2.460 | 27 contexts |
| Count, 3-gram | 2 characters | 2.198 | 2.233 | 2.239 | 592 contexts |
| Count, 7-gram | 6 characters | 1.778 | 2.546 | 2.546 | 45,440 contexts |
| Linear, 2-gram | 1 character | 2.454 | 2.458 | 2.462 | 756 parameters |
| Linear, 3-gram | 2 characters | 2.337 | 2.342 | 2.348 | 1,485 parameters |
| Linear, 7-gram | 6 characters | 2.184 | 2.209 | 2.217 | 4,401 parameters |
| MLP, 2-gram | 1 character | 2.457 | 2.459 | 2.464 | 7,897 parameters |
| MLP, 3-gram | 2 characters | 2.223 | 2.238 | 2.247 | 9,897 parameters |
| **MLP, 7-gram** | 6 characters | 1.953 | 2.047 | **2.063** | 17,897 parameters |

- **Counting does not scale with context.** 18.3% of the 7-gram contexts in the test set never occur in training. A full 7-gram count table would also need about 42 GB, so the notebook stores only observed contexts.
- **Neural models share what they learn.** Their parameters are reused across contexts, so longer context helps instead of hurting.
- **The GPT notebook demonstrates the method only.** It is set to 2 training steps on 7,000 tokens so that it runs on a CPU. Validation loss moves from 7.666 to 7.515, and the generated text is not meaningful.

## Run the notebooks

Tested with Python 3.13.5 on Windows 11, on the CPU. In PowerShell, from this folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install notebook torch==2.16.0 pandas==3.1.2 matplotlib==3.11.2 tqdm==4.70.2
.\.venv\Scripts\python.exe -m notebook
```

Notebooks 1 to 4 need only these packages and `names.txt`, which is included.

### Extra steps for the GPT notebook

1. **Supply a training text.** The project used the French edition of a *Harry Potter* novel, which is under copyright and is not included. Save any long UTF-8 text as `harry-potter-7.txt` in this folder. The notebook warns you if it has fewer than 1 million characters.
2. **Create the folder for the weights:** `mkdir content`
3. **Install the extra packages.** The second cell installs Gradio, spaCy, and the `en_core_web_sm` model.

Each of the two training cells took about four minutes on a CPU. To train properly, raise `max_iters` (the original value was 3000) and encode the whole text instead of `text[0:7000]`. A GPU is strongly recommended.

> **The last cell creates a public link.** It calls `demo.launch(share=True)`, which lets anyone with the link use the app while it runs. Use `demo.launch()` to keep it on your computer.

## Files

```text
.
├── README.md
├── Bigrams_part1.ipynb
├── Bigrams_part2.ipynb
├── Part1_Counting_3gram_7gram.ipynb
├── Part2_Neural_3gram_7gram.ipynb
├── GPTFromScratch.ipynb
├── model.py             Transformer: attention heads, blocks, GPT model
├── utils.py             Tokenizers, batching, loss estimation, saving weights
├── names.txt            32,033 first names
├── BigramRowSum.png     Illustration of row sums in the bigram count table
└── html/                Browser copies of notebooks 1 and 2
```

In the GPT notebook, outputs that printed passages from the novel, local file paths, or an expired share link have been removed.

## Credits

- Based on course material by Auday Berro, 2025.
- The bigram and GPT material builds on Andrej Karpathy's [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) tutorial.
- The GPT code is based on [Luckyluuuc/GPTmodel](https://github.com/Luckyluuuc/GPTmodel).
- Transformer architecture: [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
