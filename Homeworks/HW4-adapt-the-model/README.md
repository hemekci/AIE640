# HW4: Adapt the Model

**Covers:** Weeks 9–12 (book chapters 9–12) · **Due:** Week 13, 24 Dec 2026, 23:59 (Turkey time) · **Weight:** 5% · **Expected effort:** 8 hours

Individual work. Runs on Google Colab with a free T4 GPU.

**AI tools are allowed.** The grade rewards what only you can supply: your predictions before you run an experiment, your reading of your own outputs, and your audit of AI-written code (Part E). Inspect your data and outputs; a solution that only follows the recipe will miss things.

## The question

In HW1 and HW2 you classified movie reviews with frozen models and prompts. Here you adapt models instead — with few labels, with all labels, and with a parameter-efficient method — and decide when adaptation is worth it. You also try a model that reads images.

## Part A: Seeing without training (Chapter 9) — 16 points

Data: the first 1,000 images of the `test` split of [`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10). Model: `openai/clip-vit-base-patch32`.

1. Zero-shot classification with two prompt templates: `"{label}"` and `"a photo of a {label}."`. Report the accuracy of each.
2. Show the confusion matrix of the better template and the 3 most confused class pairs; explain one of them with example images.

## Part B: Few labels or all labels? (Chapters 10–11) — 33 points

**Predict first.** Before you run B1–B3, write one or two sentences in a Markdown cell: what accuracy do you expect from each, and why? After the runs, compare your predictions with the results. Your reasoning is graded, not whether you guessed right.

Data: [`rotten_tomatoes`](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes); report on the full `test` split.

1. **SetFit** with `sentence-transformers/paraphrase-mpnet-base-v2`, 16 labelled examples per class sampled from `train`, default SetFit training. Repeat with sampling seeds 0, 1 and 2 and report the mean and standard deviation of test accuracy.
2. **Full fine-tuning** of `distilbert-base-uncased` on the whole `train` split (1 epoch, learning rate 2e-5, batch size 16, `seed=42`). Report test accuracy and macro F1.
3. **Frozen encoder:** the same model and settings, but only the classification head is trained. Report test accuracy and the number of trainable parameters in both cases. Is this a fair comparison between a frozen encoder and full fine-tuning? Use your training loss to argue.
4. Put your results next to HW1 (embeddings + logistic regression) and HW2 (best prompt) in one table.

## Part C: Teaching a small LLM (Chapter 12) — 28 points

Model: `Qwen/Qwen2.5-0.5B-Instruct`. Task: answer `positive` or `negative` for a review, using the chat template.

1. **Before:** evaluate the base model zero-shot on the 200 HW2 reviews (`test.shuffle(seed=42).select(range(200))`), greedy decoding: accuracy and parse rate. Show how the raw answers look (the distinct answers and their counts) and state your parsing rule; an answer your rule cannot parse counts as wrong.
2. **LoRA:** fine-tune with `peft` (r=8, alpha=16, dropout 0.05, target modules `q_proj` and `v_proj`) on 2,000 reviews of `train` (1 epoch, learning rate 2e-4, batch size 8 — gradient accumulation is fine, `seed=42`; the loss on the answer tokens only). Report how many of your 2,000 training reviews are positive and negative, the share of trainable parameters and the training time.
3. **Predict, then evaluate.** Before evaluating, write whether you expect LoRA to help, and why. **After:** evaluate the LoRA model on the same 200 reviews, greedy decoding: accuracy and parse rate. Show 3 reviews where fine-tuning changed the answer. Did LoRA help? Explain why or why not, considering how good the base model already was.

## Part D: Recommendation — 13 points

Half a page: for a team with 100 labelled reviews, and for a team with 10,000, which approach from HW1–HW4 would you choose and why? Use your numbers (quality, variance across seeds, training cost, inference cost).

## Part E: Audit an AI solution — 10 points

Ask an AI assistant to write the code for C2 (the LoRA training). Paste the prompt you used and name the assistant. Then check its code against this brief and your data: find at least one thing that is wrong, missing or silently different from the specification (data selection, loss masking, settings, evaluation, …), show the evidence (an output, a count, a diff), and fix it. If you find nothing wrong, show the checks you made.

## Submission (one zip, fixed names)

Upload `hw4.zip` through the [submission portal](https://yunus.hacettepe.edu.tr/~hakanemekci/submit/) (course AIE640, assignment HW4). It must contain:

| File | Content |
|---|---|
| `hw4.ipynb` | Your notebook, **run top to bottom with all outputs visible** |
| `results.json` | Your main numbers in the format below |

```json
{
  "clip": {"accuracy_label_only": 0.0, "accuracy_photo_template": 0.0},
  "setfit": {"accuracies": [0.0, 0.0, 0.0], "mean": 0.0, "std": 0.0},
  "distilbert_full": {"accuracy": 0.0, "macro_f1": 0.0, "trainable_params": 0},
  "distilbert_frozen": {"accuracy": 0.0, "trainable_params": 0},
  "lora": {"trainable_share": 0.0, "train_seconds": 0.0, "train_label_counts": {"negative": 0, "positive": 0},
           "before": {"accuracy": 0.0, "parse_rate": 0.0}, "after": {"accuracy": 0.0, "parse_rate": 0.0}},
  "recommended_100_labels": "", "recommended_10000_labels": ""
}
```

## Grading (100 points)

Points per part as above. In Parts A–D, correctness and code quality (readable, settings and seeds as specified, no hard-coded results) count most; your predictions, your interpretation of your own outputs and the fairness of your comparisons are graded explicitly. Part E is graded on the finding and its evidence. The numbers in `results.json` must match the notebook outputs. Numbers are checked with tolerances that allow for differences between GPUs, seeds and library versions; timings are not compared with a reference. Late policy: 10% per day, up to 3 days; not accepted after that.
