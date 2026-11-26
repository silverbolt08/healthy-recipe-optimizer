# Evaluation summary

14 recipes x 7 goals x 3 methods = 294 runs. Settings: minimum identity preservation 0.75, at most 4 changes, lambda 0.3.

## By method

| method | goal_improvement_pct | identity_preservation | ingredient_jaccard | mass_overlap | food_group_cosine | flavor_retention | cuisine_typicality_ratio | n_changes | grade_gain | solve_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| ilp | 39.892 | 0.942 | 0.696 | 0.650 | 0.897 | 0.932 | 0.946 | 3.327 | 0.837 | 2.358 |
| greedy | 39.128 | 0.944 | 0.705 | 0.667 | 0.907 | 0.939 | 0.945 | 3.286 | 0.827 | 0.412 |
| naive | 30.744 | 0.962 | 0.704 | 0.697 | 0.882 | 0.909 | 0.974 | 2.163 | 0.602 | 0.092 |

## By goal (ILP)

| goal | goal_improvement_pct | identity_preservation | ingredient_jaccard | mass_overlap | food_group_cosine | flavor_retention | cuisine_typicality_ratio | n_changes | grade_gain | solve_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| low_calorie | 34.626 | 0.921 | 0.687 | 0.605 | 0.829 | 0.886 | 0.931 | 3.857 | 1.071 | 2.624 |
| low_fat | 51.314 | 0.947 | 0.739 | 0.675 | 0.981 | 0.958 | 0.938 | 3.214 | 0.786 | 2.499 |
| low_sat_fat | 54.494 | 0.943 | 0.704 | 0.654 | 0.980 | 0.957 | 0.923 | 3.214 | 0.786 | 2.270 |
| low_sugar | 42.538 | 0.945 | 0.792 | 0.758 | 0.840 | 0.908 | 0.992 | 2.714 | 0.500 | 2.502 |
| low_sodium | 35.563 | 0.968 | 0.732 | 0.803 | 0.984 | 0.994 | 0.999 | 2.857 | 0.286 | 2.330 |
| high_protein | 25.566 | 0.937 | 0.626 | 0.532 | 0.883 | 0.949 | 0.909 | 3.429 | 1.143 | 2.324 |
| balanced | 35.144 | 0.933 | 0.591 | 0.521 | 0.785 | 0.867 | 0.932 | 4.000 | 1.286 | 1.959 |

## Nutri-Score grade changes (ILP)

- improved: 59 / 98 runs
- unchanged: 39
- worse: 0

## Culinary similarity model (ILP)

Expert = curated rule scores only; hybrid = mean of the expert score and the database evidence (FlavorDB flavor, CulinaryDB usage, pairing and cuisine fit); data = database evidence only.

| model | goal_improvement_pct | ingredient_jaccard | mass_overlap | flavor_retention | cuisine_typicality_ratio | pairing_coherence_change | n_changes |
|---|---|---|---|---|---|---|---|
| expert | 39.190 | 0.702 | 0.663 | 0.928 | 0.941 | -0.086 | 3.316 |
| hybrid | 39.892 | 0.696 | 0.650 | 0.932 | 0.946 | -0.084 | 3.327 |
| data | 40.031 | 0.634 | 0.591 | 0.929 | 0.947 | -0.076 | 3.724 |

Paired comparison, hybrid vs expert over the 98 recipe x goal runs (Wilcoxon signed-rank):

| metric | mean_diff_hybrid_minus_expert | hybrid_better | hybrid_worse | wilcoxon_p |
|---|---|---|---|---|
| goal_improvement_pct | 0.702 | 12 | 12 | 0.151 |
| ingredient_jaccard | -0.007 | 5 | 9 | 0.271 |
| mass_overlap | -0.013 | 5 | 9 | 0.140 |
| flavor_retention | 0.004 | 11 | 11 | 0.833 |
| cuisine_typicality_ratio | 0.005 | 11 | 0 | 0.001 |
| pairing_coherence_change | 0.002 | 3 | 7 | 0.484 |

## Database validation

Spearman correlation between the database-derived similarity of each curated substitution and its expert similarity score:

| signal | rules | spearman_rho | p_value |
|---|---|---|---|
| FlavorDB flavor similarity | 84 | 0.523 | 0.000 |
| CulinaryDB usage similarity | 84 | 0.479 | 0.000 |
| Ahn et al. compounds vs FlavorDB molecules (ingredient pairs) | 1711 | -0.040 | nan |

## Independent check of cuisine typicality

Similarity learned on one half of CulinaryDB; typicality measured on the other half and on Ahn et al.'s separate recipe corpus. Paired against the expert model (Wilcoxon signed-rank):

| model | measure | model_mean | expert_mean | better | worse | wilcoxon_p |
|---|---|---|---|---|---|---|
| hybrid | goal improvement % | 39.892 | 39.190 | 12 | 12 | 0.151 |
| hybrid | cuisine typicality on held-out half of CulinaryDB | 0.946 | 0.941 | 11 | 0 | 0.001 |
| hybrid | cuisine typicality on Ahn et al. corpus | 0.952 | 0.946 | 6 | 5 | 0.509 |
| hybrid without cuisine term | goal improvement % | 39.905 | 39.190 | 13 | 11 | 0.089 |
| hybrid without cuisine term | cuisine typicality on held-out half of CulinaryDB | 0.945 | 0.941 | 6 | 5 | 0.122 |
| hybrid without cuisine term | cuisine typicality on Ahn et al. corpus | 0.953 | 0.946 | 9 | 2 | 0.031 |
| hybrid, flavor + usage only | goal improvement % | 39.904 | 39.190 | 13 | 11 | 0.089 |
| hybrid, flavor + usage only | cuisine typicality on held-out half of CulinaryDB | 0.946 | 0.941 | 8 | 4 | 0.034 |
| hybrid, flavor + usage only | cuisine typicality on Ahn et al. corpus | 0.952 | 0.946 | 8 | 4 | 0.226 |

## Largest improvements (ILP)

| recipe | goal | goal_improvement_pct | identity_preservation | nutriscore_grade_before | nutriscore_grade_after | changes |
|---|---|---|---|---|---|---|
| Creamy Tomato Soup | low_sat_fat | 94.950 | 0.953 | C | B | butter: Replace with olive oil; heavy cream: Replace with greek yogurt |
| Fudgy Brownies | low_sugar | 91.128 | 0.950 | E | D | granulated sugar: Replace with erythritol sweetener; semisweet chocolate chips: Replace with dark chocolate |
| Creamy Tomato Soup | low_fat | 85.808 | 0.952 | C | B | butter: Use 50% less; heavy cream: Replace with greek yogurt |
| Classic Chocolate Chip Cookies | low_sugar | 83.309 | 0.925 | E | D | butter: Replace 1/4 with canola oil; granulated sugar: Replace with erythritol sweetener; packed brown sugar: Replace with erythritol sweetener; semisweet chocolate chips: Replace with dark chocolate |
| Banana Bread | low_sugar | 77.639 | 0.981 | D | C | packed brown sugar: Replace with erythritol sweetener |
| Baked Mac and Cheese | low_sugar | 76.642 | 0.878 | D | D | elbow macaroni: Use 25% less; whole milk: Replace with unsweetened almond milk; heavy cream: Use 50% less; breadcrumbs: Replace with rolled oats |
| Butter Chicken | low_sat_fat | 66.622 | 0.955 | C | B | plain yogurt: Replace with greek yogurt; butter: Use 25% less; vegetable oil: Replace with canola oil; heavy cream: Replace with greek yogurt |
| Baked Mac and Cheese | low_sat_fat | 65.306 | 0.930 | D | B | butter: Replace with olive oil; whole milk: Replace with skim milk; heavy cream: Replace with greek yogurt; shredded sharp cheddar cheese: Replace with reduced-fat cheddar |
| Classic Cheeseburgers | low_fat | 65.012 | 0.949 | D | B | ground beef: Replace with lean ground beef; cheddar cheese: Replace with reduced-fat cheddar; mayonnaise: Replace with greek yogurt |
| Gajar Halwa | low_sugar | 62.549 | 0.979 | B | A | whole milk: Replace 1/4 with unsweetened almond milk; sugar: Replace with erythritol sweetener |
