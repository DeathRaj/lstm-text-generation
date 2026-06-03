# Generative AI with LSTM - Text Generation

## Project Overview
This project builds a word-level LSTM text generator. It trains on **The Complete Works of William Shakespeare** from Project Gutenberg and generates new text from seed input.

## Dataset
Dataset used:
- **The Complete Works of William Shakespeare** by William Shakespeare
- Source: Project Gutenberg eBook #100
- Plain text URL: `https://www.gutenberg.org/files/100/100-0.txt`

The script downloads the dataset automatically if the `.txt` file is not already available.

## Model Architecture
The model uses:
1. **Embedding layer** to convert word IDs into dense vectors
2. **LSTM layers** to learn word sequence patterns
3. **Dropout** to reduce overfitting
4. **Linear output layer** to predict the next word
5. **Softmax sampling** during text generation

Loss function:
- CrossEntropyLoss

Optimizer:
- Adam

Training control:
- Validation split
- Early stopping
- Best model checkpoint saving

## How to Run

### 1. Install requirements
```bash
pip install -r requirements.txt
```

### 2. Quick test run
```bash
python lstm_text_generation_pytorch.py --epochs 1 --max_tokens 20000 --max_vocab 3000 --num_threads 1
```

### 3. Better training run
```bash
python lstm_text_generation_pytorch.py --epochs 10 --max_tokens 200000 --max_vocab 10000 --seq_length 40 --num_threads 1
```

### 4. Full dataset training
```bash
python lstm_text_generation_pytorch.py --epochs 20 --max_tokens 0 --max_vocab 15000 --seq_length 50 --num_threads 1
```

`--max_tokens 0` means the script uses the full dataset.

## Output Files
After training, the `outputs/` folder contains:
- `best_lstm_text_generator.pt` — best model checkpoint
- `generated_samples.txt` — generated text from seed inputs
- `training_history.json` — train/validation loss history
- `word_to_idx.json` and `idx_to_word.json` — vocabulary mappings
- `config.json` — training configuration

## Bonus Experiment Suggestions
Try these experiments and compare generated text quality:

| Experiment | Expected Effect |
|---|---|
| Increase `--epochs` from 1 to 10+ | Better grammar and Shakespeare-like phrases |
| Increase `--seq_length` from 20 to 50 | Better long-context generation |
| Increase `--hidden_dim` from 128 to 256/512 | More model capacity but slower training |
| Increase `--max_tokens` | More training data and better vocabulary coverage |
| Temperature `0.5` | Safer, repetitive output |
| Temperature `1.0` | More creative but more errors |

## Notes
A short 1-epoch CPU run is only for testing the code. For a better interview submission, train for at least 10 epochs with 200,000+ tokens or use the full dataset if your laptop/GPU can handle it.

## Demo Output from a Tiny 1-Epoch Run
These samples prove the pipeline runs end-to-end. For final submission quality, train for more epochs and more tokens.

```text
Seed: to be or not to be
Generated: to be or not to be pitch make death measure couldst tyre glass deface was some lifts spend bounteous succession ado my dream william fore deserv

Seed: shall i compare thee
Generated: shall i compare thee despite gracious tell pilgrimage dream happies count usury bequest pitch calls lost herald must tragedy worms fuel as play do

Seed: all the world is a stage
Generated: all the world is a stage within meet sums beguile buriest sum gracious glass frank now ado image pilgrimage niggarding of measure will warm not new
```
