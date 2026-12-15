# CAdRPO: a controlled study on six financial tasks

Code and results for the paper *"CAdRPO: A Controlled Study of Curriculum-Adaptive Difficulty–Reward Policy
Optimization on Financial Tasks"* (submitted to IEEE Access).

The study trains small GRU policies with seven RL fine-tuning baselines (GRPO, REINFORCE++, DAPO, GSPO, SimPO,
ORPO, RLOO), CAdRPO, three prior curriculum methods (LILO, online difficulty filtering, SPEED-RL), sample-matched
controls, and GRPO++, DAPO++ and RLOO++, on six tasks built from public data:

| Task | Data | Score |
|---|---|---|
| T1 | FinQA | accuracy of the written arithmetic operations |
| T2 | S&P 500 daily prices, 2013–2018 | daily profit of an open-to-close book |
| T3 | ConvFinQA | accuracy of the multi-step program (dev set) |
| T4 | 31 large US stocks, 2006–2017 | success rate of a tool-using screening agent |
| T5 | HH-RLHF helpful split, finance questions | held-out preference accuracy |
| T6 | HH-RLHF harmless split, financial-crime requests | held-out preference accuracy |

## Files

| File | What it is |
|---|---|
| `cadrpo_final.ipynb` | The complete code: data download, tasks, model, all methods, the experiment grid (600 runs), the validation runs (204 runs), statistics, cumulative regret and all figures. Saved **with the outputs of the run that produced every number in the paper**. |
| `t4_grid/run_t4.py` | Trains the 48 runs of the paper's T4 table that crosses the three sampling schemes with the difficulty bonus. It loads the code from `cadrpo_final.ipynb`. |
| `t4_grid/t4_grid_per_seed.csv` | Per-seed scores of those 48 runs. |

## How to reproduce

**Main results.** Open `cadrpo_final.ipynb` in Kaggle (recommended: 4 CPU cores, Internet on, no accelerator
needed) or Google Colab, and run all cells. The public datasets are downloaded automatically.

- Run time on a 4-core CPU: about 290 minutes for the main grid and 76 minutes for the validation runs.
- Every run is saved in `results/jobs/` as soon as it finishes, so an interrupted run continues where it stopped.
- On Colab the notebook saves to Google Drive (`MyDrive/cadrpo`), so a disconnect loses no finished runs.

**T4 sampling × bonus grid.** From the repository's main folder:

```bash
python t4_grid/run_t4.py
```

It needs `cadrpo_final.ipynb` in the main folder and the data downloaded by the notebook (`data/`).
48 runs, about 40 minutes on one CPU core.

## Requirements

Python 3.10 or newer, PyTorch 2, NumPy, pandas, SciPy and Matplotlib. No GPU is needed: the models are small
GRU policies and run on the CPU.

## Note on reproducibility

All runs in one comparison were trained in the same execution, so the paired comparisons do not depend on the
software version. Retraining with a different PyTorch version or hardware gives slightly different individual
scores; the 48 T4 runs, for example, were trained in a second environment, where full CAdRPO scores 0.886
against 0.896 in the main run.
