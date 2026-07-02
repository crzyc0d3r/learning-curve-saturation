# learning-curve-saturation

A tiny, single-file experiment answering a practical modeling question:
**should you spend time gathering more data, or has your model already
saturated?**

When feature engineering and model swaps only give marginal gains, the usual
suspect is insufficient data — but collecting data is expensive, so it pays to
check first. The check is a cumulative-subset learning curve:

1. Split the training set into `k` equal parts (7-12 works well).
2. Train the same model on part 1, then parts 1-2, then 1-3, and so on.
3. Score every model on one fixed validation set and plot the curve.

Two shapes are possible:

- **Rising curve** — validation performance is still climbing when you reach
  100% of your data. More data will likely help.
- **Flat curve** — performance plateaued well before 100%. More data is
  unlikely to move the needle; look at features, architecture, or labels
  instead.

The script builds two synthetic scenarios that produce exactly these two
shapes (a hard problem with little data, and an easy problem with ample data),
prints a per-slice accuracy table with an automatic verdict, and saves the
combined plot.

## Code map

| File | Responsibility |
|------|----------------|
| `learning_curve.py` | Everything: cumulative-subset curve computation, saturation heuristic, two synthetic scenarios, plotting |
| `requirements.txt` | numpy, scikit-learn, matplotlib |

(Single-file demo, so no architecture diagram needed.)

## Run it

```bash
pip install -r requirements.txt
python learning_curve.py
```

Output: a per-slice accuracy table for both scenarios, a verdict line for
each, and `learning_curves.png` with both curves.

## Notes

- The verdict heuristic is deliberately simple: mean accuracy gain per slice
  over the last three slices, compared to a tolerance. Adapt the tolerance to
  your metric's noise floor.
- scikit-learn's built-in [`learning_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.learning_curve.html)
  utility does the same thing with cross-validation; this repo implements it
  explicitly so the mechanics are visible.
