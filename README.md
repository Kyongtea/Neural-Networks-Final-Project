# Early Sketch Recognition

This project compares four models that recognize incomplete sketches from Google Quick, Draw!.

## Run the notebook

Open [final_notebook.ipynb](final_notebook.ipynb) in Jupyter and choose **Run All**. The first run downloads the dataset and pretrained DoodleNet weights. The notebook trains the four models and generates the comparison results.

## Run the GUI

```bash
python final_gui.py
```

The GUI uses `quickdraw_models.py` and the four trained checkpoints in `models/`. Keep them beside `final_gui.py`.

Both use PyTorch, NumPy, and Pillow. The notebook also uses pandas and Matplotlib, and the GUI uses Tkinter.