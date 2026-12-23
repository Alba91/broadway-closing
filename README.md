# Does early box office predict the closing of a Broadway show?

Semester project, Advanced Data Analytics, HEC Lausanne, Autumn 2026. Author: Alexandre Levenishti.

Using weekly box-office data for every Broadway production from 1985 to 2020, the project asks four questions: can the first four weeks of a run predict that it closes within six months; what carries that signal, the level of box office or the shape of the start; how long a run will last; and what a producer should do with the prediction.

- **Paper:** `paper/main.pdf` (source `paper/main.tex`, SIAM article style)
- **Presentation:** recorded video (12 min 30 s), https://youtu.be/2Z-sH1-RX6U (script in `presentation/video_script.md`)

## Main results

| | Test result (runs opening 2010-2019) |
|---|---|
| Logistic regression, closes within 26 weeks | AUC 0.806 (0.75-0.81 across four rolling test periods) |
| Random forest | AUC 0.808 (no significant gain) |
| Adding the type of start from the clustering | AUC 0.804 (no gain) |
| Ridge regression on log run length | R² 0.24, typical error factor 1.76 |
| Logistic regression with 1 / 4 / 8 weeks of data | AUC 0.77 / 0.80 / 0.84 (runs of 9+ weeks) |
| Cox survival model (censored runs kept) | C-index 0.70 |
| Calibrated logit, decision curve | beats both simple rules at every threshold 0.30-0.95 |
| Stylised dollar value (15% margin, t = 0.7) | about USD 47 million saved on 370 test runs |
| Neural network, k-NN, LSTM, text (TF-IDF + naive Bayes) | AUC 0.808 / 0.800 / 0.818 / 0.816: no significant gain over the logit |
| Gaussian process on run length | R² 0.34, 94% of test runs inside their 90% interval |
| PCA, hierarchical clustering, DBSCAN | the types of start are a continuum, not natural groups |
| Q-learning weekly closing policy (break-even 70%) | +USD 11m vs keeping every run, +USD 35m vs a myopic rule |

## Repository layout

```
data/raw/            raw files (grosses.csv, cpi.csv, synopses.csv), written by notebook 01
data/processed/      cleaned weekly panel and one row per run, written by notebook 02
src/broadway.py      cleaning rules, run construction, features, samples, train/test split
notebooks/           one notebook per stage, run in this order:
  01_get_data            download the raw files
  02_clean_and_build     clean, build runs and features, write the cleaning log
  03_classification      logistic regression, random forest, neural network, k-NN, tree
  04_clustering          k-means, Gaussian mixture, PCA, hierarchical clustering, DBSCAN
  05_regression          ridge, random forest and Gaussian process on run length
  06_weeks_observed      AUC with 1 to 8 weeks of data
  07_survival            Kaplan-Meier curves and Cox model
  08_decision            calibration, decision curve and dollar illustration
  09_sequence_lstm       LSTM on the week-by-week box office (PyTorch)
  10_text                TF-IDF and naive Bayes on the show summaries
  11_abandonment_rl      weekly closing policy learned by Q-learning
  12_figures_tables      every figure and table of the paper
results/             model outputs written by notebooks 03-11
figures/, tables/    figures (PDF, PNG) and LaTeX tables written by notebook 12
paper/               the paper
```

## How the notebooks answer the paper's four questions

The notebooks follow the stages of the work; the paper's Results section follows the four questions. This map links the two.

| Question (paper section) | Notebooks |
|---|---|
| 1. Can closing be predicted? (6.1) | 03 |
| 2. What carries the signal: level or shape? (6.2) | 04, 09, 10, 06 |
| 3. How long will a run last? (6.3) | 05, 07 |
| 4. What should a producer do? (6.4) | 08, 11 |

Notebooks 01 and 02 prepare the data for all four; notebook 12 draws every figure and table.

## How to run

In the Nuvolos workspace (JupyterLab, Python 3.12) or any Python 3.10+ environment:

```bash
python -m venv ~/venv-ada && source ~/venv-ada/bin/activate   # a separate environment
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m ipykernel install --prefix="$VIRTUAL_ENV" --name python3
./run_all.sh                      # runs the twelve notebooks in order
```

The Nuvolos base environment has older versions of scikit-learn, SciPy and NumPy and no lifelines, so the separate environment keeps the exact versions used for the paper; the extra index installs the CPU-only build of PyTorch. Or open the notebooks in JupyterLab and run them in order with *Kernel > Restart Kernel and Run All Cells*.

- **Running time:** about 5 minutes in the course's Nuvolos workspace (measured: 4 min 47 s, Python 3.12) and about 10 minutes on a 2-core laptop without a GPU, mostly in notebooks 03, 05 and 06, which tune the models, fit the Gaussian process and bootstrap. The first installation takes a few more minutes.
- **Output:** the processed data in `data/processed/`, model results in `results/`, and every figure and table of the paper in `figures/` and `tables/`.
- **Resources:** nothing beyond the provided workspace. No GPU.
- **Internet:** notebook 01 downloads the raw files; if the download fails, it uses the copies in `data/raw/`.
- **Randomness:** every random step uses the seed 42 set in `src/broadway.py`. With the versions in `requirements.txt`, a fresh run reproduces the results files exactly; other scikit-learn versions can change the random forest's numbers slightly.
- **Keys:** none needed.

`paper/main.pdf` was compiled on Overleaf with the SIAM template ("Template for SIAM journals", class `siamart171218`). To recompile it, open that template, upload `paper/main.tex` and the folders `figures/` and `tables/`, set `main.tex` as the main document (Menu > Main document), and change `\graphicspath{{../figures/}}` to `\graphicspath{{figures/}}` and `\newcommand{\tabdir}{../tables}` to `\newcommand{\tabdir}{tables}`.

## Data and licence

Weekly Broadway grosses, a monthly CPI series and short show summaries, collected from [Playbill](https://www.playbill.com/grosses) (figures of The Broadway League), as released by the TidyTuesday project on 28 April 2020:
https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-04-28

The TidyTuesday repository is released under the CC0 1.0 licence. The underlying figures are published by Playbill and The Broadway League; they are used here for academic, non-commercial work.

## Tools

Code and text were written with the help of Claude (Anthropic). Each notebook and `src/broadway.py` states at the top what was requested; Appendix A of the paper gives the declaration of tools used.
