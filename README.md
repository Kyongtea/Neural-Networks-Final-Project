# Early Sketch Recognition

A neural networks project investigating how early a model can
recognize an unfinished drawing.

## Baseline
- Small CNN trained on complete sketches
- 10 Quick Draw categories
- Evaluation at 25%, 50%, 75%, and 100% of recorded points

## Run
Open quickdraw_baseline.ipynb in Jupyter or VS Code and run all cells.
The notebook installs dependencies and downloads the required subset.

## Planned experiments
- CNN trained on partial sketches
- LSTM using stroke sequences
- Shuffled stroke order comparison
- Human-versus-model guessing GUI
