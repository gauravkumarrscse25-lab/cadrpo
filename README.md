# Do Difficulty-Aware Rewards and Curricula Help Group-Based Policy Optimization?

Code and results for the paper *"Do Difficulty-Aware Rewards and Curricula Help Group-Based Policy Optimization?
A Compute-Matched Study of CAdRPO on Financial Tasks"* by Gaurav Kumar, Avanish Pratap Singh, Lakshmanan Kailasam,
Indra Deep Mastan and Sanjay Kumar Singh (Indian Institute of Technology (BHU) Varanasi), submitted to IEEE Access.

The study asks whether a difficulty-aware curriculum and reward improve critic-free policy optimization once their
extra sampling is accounted for. It trains small GRU policies with seven RL fine-tuning baselines (GRPO,
REINFORCE++, DAPO, GSPO, SimPO, ORPO, RLOO), CAdRPO, three prior curriculum methods (LILO, online difficulty
filtering, SPEED-RL), sample-matched controls, GRPO++, DAPO++ and RLOO++, and four additional baselines
(GRPO-LEAD, Dr. GRPO, DAPO+GRESO, and the T4 baselines with type-based sampling), on six tasks built from public data:

| Task | Data | Score |
|---|---|---|
| T1 | FinQA | accuracy of the written arithmetic operations |
| T2 | S&P 500 daily prices, 2013–2018 | daily profit of an open-to-close book |
| T3 | ConvFinQA | accuracy of the multi-step program (dev set) |
| T4 | 31 large US stocks, 2006–2017 | success rate of a tool-using screening agent |
| T5 | HH-RLHF helpful split, finance questions | held-out preference accuracy |
| T6 | HH-RLHF harmless split, financial-crime requests | held-out preference accuracy |

## Files

| File | What it is | Paper |
|---|---|---|
| `cadrpo_final.ipynb` | The complete code: data download, tasks, model, all methods, the experiment grid (600 runs), the validation runs (204 runs), statistics, cumulative regret and all figures. Saved **with the outputs of the run that produced the main numbers in the paper**. | Sections VI–VIII, supplementary material |
| `t4_grid/run_t4.py` | Trains the 48 T4 runs that cross the three sampling schemes with the difficulty bonus (8 seeds each). | Table S5 |
| `t4_grid/t4_grid_per_seed.csv` | Per-seed scores of those 48 runs. | Table S5 |
| `extra_runs/run_extra.py` | Trains the additional baselines: GRPO-LEAD (built on GRPO with the same loss, KL term and reference model), its unit-weight check, Dr. GRPO and DAPO+GRESO on T1 and T3, and the seven baselines and GRPO-LEAD with CAdRPO's type-based sampling on T4, with CAdRPO, GRPO and DAPO for pairing. | Section VIII-E, Table 13, supplement Section S1 |
| `extra_runs/extra_per_seed.csv` | Per-seed scores of those 137 runs (132, plus 5 for the unit-weight check). Seeds 100–104 on T1 and T3, 100–107 on T4. | Section VIII-E, Table 13, supplement Section S1 |
| `extra_runs/run_dapo_t3.py` | DAPO and DAPO++ on T3, seeds 100–119. Seeds 100–104 are the original seeds; 105–119 are new. | Section VIII-F |
| `extra_runs/dapo_t3_per_seed.csv` | Per-seed scores of those 40 runs. | Section VIII-F |

## How to reproduce

**Main results.** Open `cadrpo_final.ipynb` in Kaggle (recommended: 4 CPU cores, Internet on, no accelerator
needed) or Google Colab, and run all cells. The public datasets are downloaded automatically.

- Run time on a 4-core CPU: about 290 minutes for the main grid and 76 minutes for the validation runs.
- Every run is saved in `results/jobs/` as soon as it finishes, so an interrupted run continues where it stopped.
- On Colab the notebook saves to Google Drive (`MyDrive/cadrpo`), so a disconnect loses no finished runs.

The scripts below load the code from `cadrpo_final.ipynb`, so run them **from the repository's main folder**.
They download the data they need, and each finished run is saved in `jobs/`, so an interrupted script resumes.

**T4 sampling × bonus grid (Table S5).**

```bash
python t4_grid/run_t4.py
```

**Additional baselines (Section VIII-E).** Arguments: task, comma-separated methods, comma-separated seeds.

```bash
# T1 and T3: GRPO-LEAD, Dr. GRPO and DAPO+GRESO, with GRPO, DAPO and CAdRPO for pairing
python extra_runs/run_extra.py T1 "GRPO,DAPO,CAdRPO,GRPO-LEAD,Dr. GRPO,DAPO+GRESO" 100,101,102,103,104
python extra_runs/run_extra.py T3 "GRPO,DAPO,CAdRPO,GRPO-LEAD,Dr. GRPO,DAPO+GRESO" 100,101,102,103,104

# T1: unit-weight check (alpha = 0, A = B = 1), which should reproduce GRPO
python extra_runs/run_extra.py T1 "GRPO-LEAD (unit)" 100,101,102,103,104

# T4: baselines and GRPO-LEAD with type-based sampling, and CAdRPO
python extra_runs/run_extra.py T4 "CAdRPO,GRPO (types),REINFORCE++ (types),DAPO (types),GSPO (types),SimPO (types),ORPO (types),RLOO (types),GRPO-LEAD (types)" 100,101,102,103,104,105,106,107
```

GRPO-LEAD uses alpha = 0.05, A = 0.4, B = 1.5, rho0 = 0.75 and k = 10 (`LEAD_PARAMS` in `run_extra.py`).

**DAPO vs DAPO++ on T3 (Section VIII-F).**

```bash
python extra_runs/run_dapo_t3.py
```

## Requirements

Python 3.10 or newer, PyTorch 2, NumPy, pandas, SciPy and Matplotlib. No GPU is needed: the models are small
GRU policies and run on the CPU.

## Note on reproducibility

All runs in one comparison were trained in the same execution, so the paired comparisons do not depend on the
software version. Retraining with a different PyTorch version or hardware gives slightly different individual
scores. The T4 grid, the additional baselines and the DAPO++ rerun were trained in a second environment, where
full CAdRPO scores 0.638, 0.432 and 0.886 on T1, T3 and T4, against 0.636, 0.425 and 0.896 in the main run.

## Citation

If you use this code, please cite the paper and the archived version of this repository on Zenodo.
