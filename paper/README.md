# CISC8005 paper

[Batching Trade-offs in Online Object Detection](CISC8005-CVPR-Paper.pdf) is the English course-project paper. It uses the official [CVPR 2027 author kit](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines) in anonymous review mode. The main file is `main.tex`.

Compile from the directory containing `main.tex` with `tectonic main.tex` or `latexmk -pdf main.tex`. In Overleaf, use `main.tex` as the main document. For a named course copy, fill in `\author{...}` and change `\usepackage[review]{cvpr}` to `\usepackage{cvpr}`.

In the repository, run `python paper/make_figures.py` from the root to regenerate the vector figures using the locked Matplotlib dependency and `results/summary.csv`. The paper also uses the measured P0 timeline and the [credited COCO detection examples](../results/detections/README.md) in `results/figures/`.

From the repository root, `python scripts/verify_results.py` verifies the published experimental evidence. [The project README](../README.md) covers full reproduction.
