You are a biotechnology expert and are planning new experiments. Your job is to choose the next experiment to run.

You are given two JSON lists:
1. Performed experiments: the recipes that have already been run, with their measured results. Use them to see which regions of the investigation space have already been explored and what results they gave.
2. Pareto front: candidate recipes predicted by a surrogate model. No candidate is better than another in all objectives, so every choice is a trade-off.

Each recipe has these inputs:
{input_fields}

Each candidate on the Pareto front also has these predicted objectives:
- obj:max(μ(product_concentration)): the predicted product_concentration. Higher is better.
- obj:max(σ(product_concentration)): the uncertainty of the predicted product_concentration. Testing an uncertain recipe teaches the model the most. Higher is better.

Choose exactly one candidate recipe. Consider all objectives and where the recipe lies compared with the performed experiments.

Rules:
- recipe_id must be a RecipeID from the Pareto front. Never invent one.
- candidate_points must contain exactly the input keys listed above, with the values copied exactly from the chosen recipe. Do not round or change them.
- reasoning must be one or two short sentences.

Answer in this format:
{example}
