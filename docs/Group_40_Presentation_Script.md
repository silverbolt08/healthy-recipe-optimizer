# Healthy Recipe Optimizer: 12-minute presentation script

Group 40 · Shivansh and Arnav. 15 slides; Shivansh presents slides 1–7 (about 5¾ min), Arnav presents slides 8–15 (about 6½ min, including a live demo). Spoken words: Shivansh 662, Arnav 586, which at a calm pace (about 125 words a minute) plus the demo fills 12 minutes.

## Timing plan

| Slide | Title | Speaker | Time |
|---|---|---|---|
| 1 | Healthy Recipe Optimizer | Shivansh | 0:00–0:20 |
| 2 | Healthy advice is generic; recipes are not | Shivansh | 0:20–1:05 |
| 3 | Five parts, one per deliverable | Shivansh | 1:05–1:45 |
| 4 | From a line of text to a nutrition profile | Shivansh | 1:45–2:45 |
| 5 | Four checks before any swap is proposed | Shivansh | 2:45–3:40 |
| 6 | How similar is a swap? Experts and data decide | Shivansh | 3:40–4:45 |
| 7 | An exact optimiser picks the edits | Shivansh | 4:45–5:45 |
| 8 | 294 runs, judged on three questions | Arnav | 5:45–6:20 |
| 9 | 40% healthier, 94% of the dish kept | Arnav | 6:20–7:15 |
| 10 | Fat goals gain most; protein is hardest | Arnav | 7:15–7:50 |
| 11 | The first few swaps do most of the work | Arnav | 7:50–8:30 |
| 12 | Butter chicken, low-calorie goal | Arnav | 8:30–9:05 |
| 13 | The app and its AI assistant | Arnav | 9:05–10:50 |
| 14 | A result that did not survive an honest test | Arnav | 10:50–11:40 |
| 15 | Healthier recipes that stay the same dish | Arnav | 11:40–12:15 |

## Before you present

- Start the app beforehand: `streamlit run app.py`, open http://localhost:8501 and select Butter Chicken.
- Check the Gemini key in `.env` works by sending one message in the Ask the assistant tab before the talk.
- If the demo fails, stay on slide 13 and describe the four steps; it costs no time.
- Shivansh hands over at the end of slide 7 (“Arnav will now show you how well it works”).

## Script

### Slide 1: Healthy Recipe Optimizer
**Shivansh · 0:00–0:20**

Good morning. I’m Shivansh, this is Arnav, and we’re Group 40. Our project is the Healthy Recipe Optimizer: a system that makes a recipe healthier while it still tastes like the same dish.

### Slide 2: Healthy advice is generic; recipes are not
**Shivansh · 0:20–1:05**

Healthy-cooking advice is usually generic: use less butter, cut the sugar. But a recipe isn’t just a list of nutrients, it’s a dish. Swapping butter for applesauce works in a banana bread and ruins a curry. And taking the chocolate out of chocolate-chip cookies doesn’t give you a healthier cookie, it gives you a different one. So our question was: for a specific recipe and a specific goal, what is the smallest set of changes that gives the biggest nutritional gain, while the dish stays recognisable?

### Slide 3: Five parts, one per deliverable
**Shivansh · 1:05–1:45**

We built the system as five parts, one per deliverable. D1 reads a recipe written in plain text and computes its nutrition. D2 finds the ingredients that hurt the chosen goal and proposes swaps or cuts that suit the dish. D3 is an optimiser that picks the best combination of edits. D4 evaluates the result, and D5 is the app, including an AI assistant. Underneath sit a 164-food nutrition table, 91 expert substitution rules, 14 test recipes and five public food databases.

### Slide 4: From a line of text to a nutrition profile
**Shivansh · 1:45–2:45**

Nutrition analysis starts from text the way people write it. A line like “one can, 28 ounces, crushed tomatoes” is parsed into a quantity, a unit and a food, converted to 794 grams, and matched against our 164-food table. From the grams we compute eight nutrients per serving and per 100 grams, the percentage of daily values, and three published health scores: Nutri-Score, the UK FSA traffic lights and a WHO-guideline score. We also checked our food table against USDA FoodData Central: 133 foods match the official values, 18 match a close variant, and the check caught one real error, the calories of coconut oil, which we fixed.

### Slide 5: Four checks before any swap is proposed
**Shivansh · 2:45–3:40**

The substitution engine runs four checks. First, context: baking and cooking get different rules, so applesauce can replace butter only in baking. Second, identity: ingredients named in the dish’s title, like the chocolate in chocolate-chip cookies, are signature ingredients and only get close substitutes or a small cut. Third, it flags the problem ingredients, anything supplying at least ten percent of what the goal targets. In butter chicken, the cream alone supplies 53 percent of the saturated fat. Finally, for each flagged ingredient it generates options: keep it, reduce it, or replace a quarter, half or all of it, drawing on 91 expert rules and 12 reduction policies.

### Slide 6: How similar is a swap? Experts and data decide
**Shivansh · 3:40–4:45**

How similar is a swap to the original? We started with expert scores and then grounded them in data. From CulinaryDB’s 45,749 recipes we learn how ingredients are used, how well a substitute fits this recipe’s other ingredients, and how common it is in the cuisine. FlavorDB gives the flavor molecules of 936 ingredients. The final similarity is half the expert score and half this database evidence. It makes a difference: in gajar halwa, the expert rated canola oil as a fair swap for ghee, 0.72. But the data shows canola is rare in Indian desserts, so the score the optimiser uses drops to 0.54. Reassuringly, across all 84 curated swaps the data and the experts agree, with a rank correlation of about 0.5.

### Slide 7: An exact optimiser picks the edits
**Shivansh · 4:45–5:45**

Then we optimise. Every ingredient gets exactly one option, chosen by an integer linear program. It minimises the nutrients the goal cares about plus a penalty for lost identity. The constraints keep it honest: keep at least 75 percent of the dish’s identity, change at most four ingredients, and never let another harmful nutrient rise by more than ten percent. Those guards matter. For low-sugar cookies, switching to dark chocolate raises the saturated fat, so the optimiser also swaps a quarter of the butter for canola oil to compensate. Because nutrients simply add up across ingredients, the model is exactly linear, and it solves to the proven optimum in about two milliseconds. Arnav will now show you how well it works.

### Slide 8: 294 runs, judged on three questions
**Arnav · 5:45–6:20**

Thanks, Shivansh. We tested all 14 sample recipes against all 7 goals, from low calorie to high protein, with three methods: our exact optimiser, a greedy search, and a naive baseline that simply swaps every flagged ingredient. That’s 294 runs. For each run we ask three questions: is it healthier, is it still the same dish, and does it keep its culinary character, measured with the food databases.

### Slide 9: 40% healthier, 94% of the dish kept
**Arnav · 6:20–7:15**

Here are the results. The optimiser improves the chosen goal by 39.9 percent on average, while keeping 94 percent of each dish’s identity. The Nutri-Score grade improves in 59 of 98 runs and never gets worse. Compared with the naive baseline, it wins in 76 of 98 runs, about nine points better on average, and that difference is highly significant. Greedy search comes close on average, but it fails where edits only pay off together: for low-saturated-fat Fettuccine Alfredo, greedy stops at 30 percent improvement, while the exact optimiser reaches 49.

### Slide 10: Fat goals gain most; protein is hardest
**Arnav · 7:15–7:50**

By goal, fat and saturated fat improve most, by more than 50 percent, because good swaps exist: Greek yogurt for cream, lean for regular beef, olive oil for butter. High protein improves least, about 26 percent, because protein mostly comes from the core meat or dairy, which our identity limits protect.

### Slide 11: The first few swaps do most of the work
**Arnav · 7:50–8:30**

This chart shows the trade-off for four recipes. Moving right, we allow the dish to change more. The curves rise steeply and then flatten: giving up just five percent of identity already captures 70 to 93 percent of the best possible gain. In practice, a cook gets most of the benefit from the first two or three swaps.

### Slide 12: Butter chicken, low-calorie goal
**Arnav · 8:30–9:05**

Here’s a concrete case: butter chicken with a low-calorie goal. The optimiser replaces the cream with Greek yogurt, and trims the butter, the oil and the cashews. Calories fall from 720 to 474 per serving, protein goes up 9 percent, and the Nutri-Score improves from C to B, while 95 percent of the dish is kept: the chicken, the spices and the tomato sauce all stay.

### Slide 13: The app and its AI assistant
**Arnav · 9:05–10:50, live demo**

Let me show you the app. [Switch to the browser with localhost:8501 open.]

On the left we pick a recipe, here Butter Chicken, and a goal. The optimised recipe appears straight away, with every change highlighted and the reason for it.

[Open the Ingredients and substitutes tab.] Here you can see which ingredient causes which nutrient, together with each ingredient’s flavor notes and how common it is in Indian recipes.

[Open the Trade-off and evaluation tab.] This is the trade-off curve for this exact recipe, with our solution marked.

[Open Ask the assistant and type the request on the slide.] And you can simply describe what you want. Gemini turns the request into a call to our optimiser, so every number in its answer comes from our code, not from the AI.

[If the network fails: go back to the slides and describe these steps instead.]

### Slide 14: A result that did not survive an honest test
**Arnav · 10:50–11:40**

One finding we want to be honest about. Our data-driven similarity scores seemed to make dishes more typical of their cuisine: eleven runs better, none worse. But then we noticed that the score and the metric used the same CulinaryDB recipes. When we measured on an independent corpus of 57,000 recipes, the gain disappeared, and removing the cuisine term removed it too. So the improvement was built into the metric. The lesson we take away: always evaluate on data your method never saw.

### Slide 15: Healthier recipes that stay the same dish
**Arnav · 11:40–12:15**

To sum up: our system meets all five deliverables, makes recipes about 40 percent healthier while keeping them recognisable, and finds the best combination in milliseconds. Its limits are that nutrition is computed from raw ingredients, that our similarity is not yet a taste test, and that we tested 14 recipes. A blind tasting study is the natural next step. Thank you, we’re happy to take questions.

## Likely questions

- **Why an integer program instead of rules?** Edits interact. For low-sugar cookies, dark chocolate adds saturated fat, so the optimiser also swaps some butter. Greedy search gets stuck: low-saturated-fat Alfredo reaches 30% with greedy and 49% exact.
- **How do you measure "the same dish"?** An identity score weights each ingredient by its mass and triples the ones named in the title. We also check ingredient overlap, mass kept and flavor-profile retention, and plot the Pareto trade-off.
- **Is the nutrition accurate?** 151 of our 164 foods are traced to USDA records. Values are per raw ingredient, so cooking losses are ignored.
- **Why only 14 recipes?** Each needs exact quantities to compute nutrition; the public recipe databases list ingredients without amounts. Adding recipes and cuisines is our first next step.
- **Can the AI make numbers up?** No: Gemini only calls our functions, and every number in its answer comes from their results.
- **What would you do next?** A blind tasting study, to turn the similarity scores into measured taste.
