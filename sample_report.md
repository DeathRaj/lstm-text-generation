# Sample Report: LSTM Text Generation

## Preprocessing
The dataset was converted to lowercase, punctuation was removed, and text was tokenized into words. A vocabulary was built using the most frequent words. Input-output pairs were created using a sliding window where each input sequence predicts the next word.

## Model
The final model contains:
- Embedding layer
- Two LSTM layers
- Dropout layer
- Linear output layer for next-word prediction

## Training
The dataset was split into training and validation sets. Early stopping and checkpoint saving were used to prevent overfitting.

## Generated Text Samples
The script saves generated outputs in `outputs/generated_samples.txt`.

Demo output from a tiny 1-epoch run:

```text
Seed: to be or not to be
Generated: to be or not to be pitch make death measure couldst tyre glass deface was some lifts spend bounteous succession ado my dream william fore deserv

Seed: shall i compare thee
Generated: shall i compare thee despite gracious tell pilgrimage dream happies count usury bequest pitch calls lost herald must tragedy worms fuel as play do

Seed: all the world is a stage
Generated: all the world is a stage within meet sums beguile buriest sum gracious glass frank now ado image pilgrimage niggarding of measure will warm not new
```

For final submission, run 10+ epochs on more tokens. The generated text will become more coherent as training improves.

## Bonus Experiment Notes
- Increasing sequence length improved context but made training slower.
- More LSTM hidden units improved text quality but required more computation.
- Lower temperature generated safer text, while higher temperature created more diverse but less stable text.
