# Early Alzheimer's diagnosis as a sequential decision

Reinforcement learning for adaptive test acquisition. Bachelor's thesis (TFG), Degree in
Artificial Intelligence, Universidade de Vigo, 2026. Author: Carmen Vázquez Triñanes.
Advisor: David N. Olivieri Cecchi. Grade: 9.9/10.

## The question

Most models for Alzheimer's diagnosis assume every test result is available from the start.
In practice a clinician orders one test, looks at the result and decides whether another one
is worth it. This project asks whether a reinforcement learning agent that chooses which test
to order, and when to stop, does better than simply fixing a good set of tests in advance.

The problem is formulated as a Markov Decision Process:

- State: demographics, results acquired so far and a mask of the tests already ordered.
- Actions: order one of six tests (cognitive scales, APOE4, MRI, FDG-PET, amyloid-PET, CSF)
  or give a diagnosis (NC, MCI or AD).
- Reward: correct diagnosis minus the cost of the tests, weighted by lambda.

Data: 823 visits from 692 subjects of the TADPOLE/ADNI cohort, split by subject.

## Results

| Policy | Mean cost | Macro AUC (95% CI) |
| --- | --- | --- |
| XGBoost, cognitive tests only | 1.0 | 0.857 (0.802 - 0.904) |
| XGBoost, cognitive + MRI + CSF | 41.0 | 0.885 (0.835 - 0.926) |
| XGBoost, all six tests | 126.0 | 0.886 (0.835 - 0.925) |
| Behavior Cloning | 42.8 | 0.855 (0.795 - 0.907) |
| Best MaskablePPO run (lambda = 1) | 1.0 | 0.863 (0.805 - 0.915) |
| Best DQN run (lambda = 0.5) | 0.6 | 0.781 (0.704 - 0.849) |

![Static Pareto frontier vs RL agents](docs/figures/pareto_rl_vs_static.png)

1. **Label leakage.** With all the predictors, cognitive tests alone reached an AUC of 0.97.
   Two of them, CDRSB and FAQ, are used by clinicians to assign the diagnosis itself. Without
   them the AUC drops to around 0.87. All the results above exclude both.
2. **Cost against accuracy.** There is a trade-off, but it saturates early. Going from cost 1
   to cost 126 adds about 0.03 of AUC.
3. **RL does not beat the static frontier in a reliable way.** The best PPO run is level with
   the cheapest static model, well inside the confidence interval, and it does not hold across
   seeds: the mean over five seeds is 0.744 (sd 0.094).

The conclusion is a condition for when this kind of RL is worth it: if the frontier saturates
in the cheap region, there is no room left for an adaptive policy to improve on it.

## Structure

```
configs/     cohort, environment and split settings (YAML)
src/tfg_alz/ data, env (Gymnasium), agents, baselines, eval
scripts/     one script per step, numbered in order
tests/       pytest
docs/        figures
data/        empty, see below
```

## Running it

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                         # tests that need the data are skipped if it is missing
```

With `TADPOLE_D1_D2.csv` and `TADPOLE_D1_D2_Dict.csv` in `data/raw/`:

```bash
python scripts/01_build_dataset.py
python scripts/02_make_splits.py
python scripts/03_run_baselines.py --exclude-leaky --output-dir runs/baselines_clean
python scripts/04_run_subset_sweep.py --exclude-leaky --output-dir runs/subset_sweep_clean
python scripts/07_generate_demonstrations.py
python scripts/08_train_bc.py
python scripts/09_evaluate_bc.py
python scripts/12_pareto_sweep.py        # trains and evaluates DQN and PPO for each lambda
python scripts/15_multi_seed_ppo.py
```

## Data

The data is not included. It belongs to the Alzheimer's Disease Neuroimaging Initiative and
its Data Use Agreement does not allow redistribution, so access has to be requested at
[adni.loni.usc.edu](https://adni.loni.usc.edu). This repository only contains code and
aggregate results.

Data used in this project were obtained from the ADNI database. The ADNI investigators
contributed to the design and implementation of ADNI and/or provided data but did not take
part in this analysis.

## References

- Janisch et al. (2019), classification with costly features.
- Shim et al. (2018), joint active feature acquisition and classification.
- Marinescu et al. (2020), the TADPOLE challenge.
