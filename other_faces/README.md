# Optional Negative Samples (`other_faces/`)

Drop photos of **other people** or **empty backgrounds** (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`) here to help YOLO learn what is **not** your face.

`prepare_dataset.py` automatically creates empty `.txt` label files for everything in this folder so the model learns not to draw a green box on other faces.

Images placed in this folder are ignored by `.gitignore`.
