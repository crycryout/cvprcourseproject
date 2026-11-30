# CISC8005 paper

[Batching Trade-offs in Online Object Detection](CISC8005-CVPR-Paper.pdf) is the English course-project paper. It uses the final layout of the official [CVPR 2027 author kit](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines) and shows the student's name and ID on the first page. The main file is `main.tex`.

Compile from the directory containing `main.tex` with `tectonic main.tex` or `latexmk -pdf main.tex`. In Overleaf, use `main.tex` as the main document.

In the repository, run `python paper/make_figures.py` from the root to regenerate the vector figures using the locked Matplotlib dependency and `results/summary.csv`. The paper also uses the measured P0 timeline and the [credited COCO detection examples](../results/detections/README.md) in `results/figures/`.

From the repository root, `python scripts/verify_results.py` verifies the published experimental evidence. [The project README](../README.md) covers full reproduction.
