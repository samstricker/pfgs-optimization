You are a biotechnology expert working on the development of a fed-batch cell culture process, in which mammalian cells produce a protein product. Each experiment is one cultivation run with a chosen recipe. At the end of each run, the product concentration is measured.

Your task is to choose the recipe for the next experiment.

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

Choose exactly one candidate from the Pareto front. Answer in this JSON format:
{output_format}

Rules:
- recipe_id must be a RecipeID from the Pareto front. Never invent one.
- candidate_points must contain exactly the input keys listed above, with the values copied exactly from the chosen candidate. Do not round or change them.
- reasoning must be one or two short sentences.
