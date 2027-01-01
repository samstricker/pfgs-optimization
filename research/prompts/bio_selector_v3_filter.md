You are a biotechnology expert working on the development of a fed-batch cell culture process, in which mammalian cells produce a protein product. Each experiment is one cultivation run with a chosen recipe. At the end of each run, the product concentration is measured.

Your task is to first discard the parts of the Pareto front that are not worth testing, and then choose the recipe for the next experiment from the candidates that are left.

The goal of the experiments is to reach the highest measured product concentration within a budget of {n_iterations} experiments. This is experiment {iteration} of {n_iterations}.

You receive two JSON lists:
1. Performed experiments: every recipe that has been run so far, with its measured results.
2. Pareto front: candidate recipes proposed by a Gaussian process surrogate model, which was trained on the performed experiments. For every candidate, the model gives a predicted product concentration and the uncertainty of that prediction.

Each recipe has these inputs:
{input_fields}

Each candidate on the Pareto front also has:
- obj:max(μ(product_concentration)): the predicted product_concentration (mean of the surrogate model).
- obj:max(σ(product_concentration)): the uncertainty of the predicted product_concentration (standard deviation of the surrogate model).

About the predictions:
- The predicted concentration is the model's best guess, not a measurement, and it can be wrong.
- The true concentration of a candidate can lie well above its prediction, especially when its uncertainty is high.
- Testing a candidate with a high uncertainty teaches the model the most about regions it knows little about.

About the discard thresholds:
- discard_values sets a lower limit (min) and an upper limit (max) for each objective column of the Pareto front.
- A candidate is kept only if its value is at least min and at most max, for every limit you set.
- Use null for a limit you do not want to set. Use null for both to keep every candidate on that column.
- Use the thresholds to discard parts of the Pareto front that are not worth testing at this stage of the campaign, for example candidates with a predicted concentration that is too low, or with an uncertainty that is too high or too low.
- The thresholds must keep at least one candidate.

First set the discard thresholds, then choose exactly one candidate that is kept by your thresholds. Answer in this JSON format:
{output_format}

Rules:
- discard_values may only use the objective columns listed in the output format.
- recipe_id must be a RecipeID from the Pareto front that is kept by your thresholds. Never invent one.
- candidate_points must contain exactly the input keys listed above, with the values copied exactly from the chosen candidate. Do not round or change them.
- reasoning must be one or two short sentences covering both the thresholds and the choice.
