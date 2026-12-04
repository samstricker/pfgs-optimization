# PFGS Studio: run a campaign on your own data

This guide walks through a full campaign in PFGS Studio:

1. Install the project.
2. Start the studio.
3. Describe your inputs and objectives.
4. Load your first experiments.
5. Compute the first Pareto front.
6. Pick the next batch.
7. Feed the lab results back in.
8. Repeat.

For what each page shows in detail, see the page table in the [main README](../../../README.md#pfgs-studio-new-interactive-workbench).

---

## 1. Install

From the repository root:

```bash
uv sync --group research
```

The `research` group is required. The studio computes each iteration with the GP and NSGA-II code in `research/helpers`.

## 2. Start the studio

```bash
uv run python -m paretodo.studio
```

Open [http://127.0.0.1:8060](http://127.0.0.1:8060).

| Option | Effect |
|---|---|
| `--port 8070` | Use another port |
| `--tracking-uri sqlite:///path/to/mlflow.db` | Open a specific MLflow store |

You don't need an MLflow server. The studio reads the SQLite store directly.

The **Store** picker in the top bar lists every `mlflow.db` below the working directory. Use it to switch between campaigns. The studio remembers your last choice.

## 3. Prepare your data

You need one CSV (or a PFGS dataset JSON) with one row per experiment:

- **one column per process input**, for example temperature, dose or electrode material
- **one column per measured output** you want to optimize or constrain, for example yield or energy use
- any other columns (IDs, dates, notes). You can ignore these later, or keep them as extra outputs.

```csv
temperature_c,voltage_v,electrode,yield,energy_kwh
30,10,Fe,0.62,1.8
35,25,Al,0.71,2.4
...
```

Categorical inputs, like `electrode`, are written as their labels.

**No data yet?** You can start from a Latin hypercube design instead (step 6, option B).

## 4. Name the campaign

Go to **Settings → New campaign → 1 · Campaign** and fill in one field.

| You type | The campaign goes to | MLflow experiment and run name |
|---|---|---|
| a name, e.g. `reactor_2026` | `./campaigns/reactor_2026/` | `reactor_2026` |
| a folder path (or click **Browse…**), e.g. `~/lab/reactor_2026` | that folder | `reactor_2026` (the folder's name) |

The hint under the field shows exactly where the campaign will be saved.

Everything for the campaign is saved in that one folder:

```
reactor_2026/
├── investigation_space.json
├── optimization_problem.json
├── initial_design.csv
├── Iteration_001/              # results of each iteration
├── Iteration_002/
├── mlflow.db                   # MLflow store of this campaign
└── mlartifacts/                # MLflow artifacts
```

The studio switches to this store as soon as the campaign starts, so the top bar points at it. A folder that already holds an `Iteration_001` is refused, so you can't overwrite a campaign by accident.

> `campaigns/` is git-ignored, so campaign data stays out of the repository.

## 5. Describe inputs and objectives

Both editors under **2 · Inputs and objectives** offer two modes:

- **From file:** load an existing JSON.
- **Create / edit:** edit the rows in the table. Use **Load from file** to copy a JSON into the table and change it.

### Investigation space: the inputs the optimizer may change

Add one row per input and choose its **Type**. The fields of the row change with the type.

| Type | Fields | Use for | Optimizer behaviour |
|---|---|---|---|
| **Continuous** | min, max, step (optional), expected error | settings you can set freely, like temperature | any value in [min, max]; on the step grid if a step is given |
| **Discrete (list)** | one field per value (**+** adds one), expected error | a numeric scale with fixed setpoints, e.g. voltages 10, 15, 25, 30 | only proposes the listed values |
| **Categorical** | one field per label (**+** adds one) | unordered choices like electrode material or strain | only proposes the listed labels |

- **Expected error** is how precisely you can set an input, for example ±0.1 V. PFGS uses it to judge how robust a recipe is when the input drifts.
- **Discrete inputs** stay numbers for the model. A result at 15 V therefore also tells the model something about 10 V and 25 V. Use Categorical only when the values have no order.

### Optimization problem: the outputs to optimize

Add one row per goal.

| Type | Meaning |
|---|---|
| **Objective (predicted mean μ)** | Optimize the predicted value of an output |
| **Uncertainty σ of an output** | Explore where the model is uncertain about an output. This is what lets PFGS explore |
| **Robust objective** | Optimize a pessimistic estimate (mean adjusted by σ) |
| **Expected improvement** | Classic Bayesian-optimization acquisition |
| **Constraint (needs a bound)** | Keep an output within a lower and/or upper bound |

Then set the **Direction** (Maximize / Minimize) and the bounds where needed.

The green line under each editor confirms the definition is valid, for example `✓ max μ(yield) · max σ(yield) · energy ≤ 2.5`. Fix anything shown in red before continuing.

**Save definitions to folder** writes the two JSON files without starting anything. This is useful for preparing a campaign in advance.

## 6. Load the first experiments

Under **3 · Initial data**, use one of these:

**A. Your data (From file)**

1. Choose the CSV (or dataset JSON) with **Browse…**.
2. Under **Columns of the file**, tell the studio what each column is:
   - `Input · <name>`: an input of the investigation space
   - `Output · <name>`: an output of the optimization problem
   - **Extra measured output**: kept under its own name and shown in the plots, but not optimized
   - **Ignore**: IDs, notes and similar
   Columns whose name matches an input or output are mapped automatically.
3. Keep **Measurements** set to **In the file / lab**.

**B. No data yet: Latin hypercube**

1. Choose **Latin hypercube (LHS)**, then set the number of samples and the seed.
2. Click **Download design** to get the lab sheet. It spreads the samples evenly across the space; categorical inputs and discrete values each get an equal share.
3. Run those experiments in the lab.
4. Come back and continue with option A, using the filled-in sheet.

(**In-silico lab** simulates the measurements with a digital bioreactor model. Use it for testing and demos only.)

## 7. Compute iteration 1

Under **4 · Compute**:

| Setting | Default | Notes |
|---|---|---|
| Population / dim | 50 | NSGA-II population per input dimension |
| Generations | 300 | NSGA-II generations |
| Compute the surrogate landscape | **off** | Needed for the Surrogate Model page. Slow with many inputs. Tick it to enable **Grid points / dim** |

The manufacturing front is not computed for a new campaign. You can compute it later (step 10).

Click **Create campaign & compute iteration 1**. The studio:

1. saves the definitions and data to the campaign folder;
2. creates the MLflow store, experiment and run;
3. trains the GP and runs NSGA-II.

The **Next Iteration** page opens and shows a live log. A toast appears when the front is ready. Click **Open …** to go straight to it.

## 8. Explore the Pareto front and pick the next batch

Open the **Pareto Front** page. The top bar should show your campaign's store and run, and the newest iteration.

1. **Look at the trade-offs.** The views are:
   - **Pairs**: every pair of objectives side by side
   - **Single 2-D**: one pair, larger
   - **Parallel**: all objectives and inputs at once
   Filled points are the best trade-offs in that 2-D view. Hover a point to see its recipe in the **Recipe inspector**.
2. **Narrow the front (optional).** Use **Requirements** to drag the sliders and exclude recipes that are off-limits, for example energy above 2 kWh. Excluded points turn grey and are skipped by Auto-select.
3. **Select recipes** in any of these ways:
   - click points, or lasso a region, in the plot
   - tick rows in **Candidate recipes**
   - **Auto-select**: picks the recipe closest to the ideal point, then spreads the rest across the front, away from experiments you already ran.
4. **Check the batch.** The chips in **Next batch** and the **Selected recipes** table above the candidate table show what is queued. Remove a recipe with the × on its chip.
5. **Save batch to MLflow** records the batch with the iteration (`selected_recipes.csv`). **Export** downloads it as CSV.

The **Design Space** page shows the same candidates in input space. It helps you see whether the batch explores new regions or stays close to existing experiments. You can also click a candidate there to add it to the batch.

## 9. Enter the lab results and compute the next iteration

Open **Next Iteration**.

1. **Load batch** fills the table with your selected recipes.
2. **Lab sheet** downloads them as a CSV for the lab.
3. After the experiments, enter the measured outputs. Either:
   - type them into the table, or
   - drop the filled CSV onto the upload box. Rows are matched by `RecipeID`; rows with all inputs and outputs are appended.
4. Optionally add hand-designed recipes with **Add recipe**, or extra space-filling points with **Add LHS**.
5. Check the validation box. It flags missing values and unknown categories, and warns about discrete values that aren't in the list.
6. Under **Compute**:
   - Keep the mode on **Next iteration**. It appends the batch and creates iteration *N + 1*. **Recompute current** re-trains on the current data and overwrites the current iteration's front.
   - **Also compute the manufacturing front** and **Compute the surrogate landscape** are **off by default**. Tick them only when you need them.
7. Click **Run iteration**.

Then go back to step 8 for the new front. Repeat until the front stops improving.

## 10. Review and finish

- **Overview:** campaign summary and best measured value per iteration.
- **Compare Iterations:** overlay two fronts and compare hypervolume and dominance to see whether the campaign is still improving.
- **Surrogate Model:** GP mean and σ landscapes. Only available for iterations computed with *Compute the surrogate landscape* ticked.
- **Manufacturing:** the exploitation front (same objectives, every σ minimised), with a recommended recipe. Click **Compute** there for any iteration. Mark recipes and export them for production.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Top bar shows another campaign | Pick the campaign's `mlflow.db` in the **Store** picker |
| "Folder already holds a campaign" | Choose a new name or folder. Existing results are never overwritten |
| "unknown category" when computing | The CSV has a label that isn't in the investigation space. Fix the typo or add the category |
| Surrogate Model page is empty | The landscape is off by default. Tick it on Next Iteration and recompute the iteration |
| Manufacturing page is empty | Click **Compute** on the Manufacturing page, or tick the box on Next Iteration |
| A run takes very long | Lower **Population / dim** or **Generations**. Keep the landscape off with many inputs |
