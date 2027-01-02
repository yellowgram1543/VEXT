# Learning Experience Plan

For everybody who writes content or builds components for VEXT: people, Claude, Antigravity, or any other AI.
It says what makes VEXT more than a text with quizzes, what already works, and what is only planned.

**The goal:** somebody who finishes the course can do the job. So learners work on real, messy data, and get useful feedback.

| # | Idea | Status | Who |
|---|---|---|---|
| 1 | Number answers with a range | **Works** in every stage | content |
| 2 | Check text outputs, in Practice and in Apply | **Works** | content |
| 3 | Real open datasets | **In use from C3.4**; older chapters: to do | content |
| 4 | Data detective problems | **Can be written now** | content |
| 5 | Beat the baseline | **Can be written now** | content |
| 6 | Helpful messages for wrong answers | **Works** in tests; choice questions: to do | content, later a component |
| 7 | One project at the end of each module | **B2.7 and C3.8 are the models**; the other modules: to do | content |
| 8 | Hidden test data and a score | **Not built.** Don't use it in chapters yet | component first |

Order: real data in C3, then one project for each module of Part B, then the rest.

## 1. Ranges
`"0.85..0.95"`. See "Number Answers: Ranges and Rounding" in [`CONTENT_GUIDE.md`](CONTENT_GUIDE.md).

## 2. Text outputs
The learner solves a problem in the notebook. When the tests pass, it prints an **output** (a sentence, a small picture, a report), and the learner pastes it on the page. Use `output_question` for Practice and `output_apply` for Apply, from `scripts/content/notebook_kit.py`. Spaces, line breaks and capital letters don't matter. Numbers with decimals may differ by one in the last place, or lie in a range (`allow=`).

Prefer a readable output over a check number. In browser chapters, the Python tests can compare texts directly.

## 3. Real datasets

| Where the code runs | Source |
|---|---|
| In the browser (A, B, C1, C2) | Datasets inside scikit-learn (`load_breast_cancer`, `load_diabetes`, `load_wine`, ...). No downloads. **Exception:** a module's project chapter may run in Colab, with a real file (B2.7) |
| In Colab (C3, D) | Files with a fixed version, scikit-learn downloads, Hugging Face, Kaggle (only datasets that need no login) |

Rules:
- **Fix the version.** For GitHub, use the commit in the address and never `master`. Otherwise the answers change one day.
- **Check the licence,** and name the source and the licence in the notebook.
- **Look at the data yourself** before you write about them. Say honestly what's wrong with them.
- Load a small part if it's enough. A cell shouldn't take longer than about a minute on a free Colab computer.
- Made-up data are still right if the learner has to *know* the truth (example: the leak in C3.3).
- `load_digits` is used in very many chapters. Choose something else where possible.

In use:

| Dataset | Address (fixed version) | Licence | Chapters |
|---|---|---|---|
| Fashion-MNIST, 70,000 product photos | `raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/` | MIT | C3.4 to C3.7 |
| Bank Marketing, 41,188 phone calls in order of time (Moro, Cortez, Rita 2014, UCI) | `raw.githubusercontent.com/selva86/datasets/c943fa8851270387c44d26efb0f9c0aac1559e11/bank-additional-full.csv` | CC BY 4.0 (UCI) | C3.8 |
| Sentence Polarity v1.0, 10,662 sentences from film reviews (Pang, Lee 2005) | `raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/sentence_polarity.zip` | CC BY 4.0 | D1.1, D1.3 (measured tables), D1.5 (notebook) |
| Three novels by Jane Austen, 1811 to 1817 (Project Gutenberg selection of NLTK) | the same address, `gutenberg.zip` | Copyright has expired | D1.2 (measured tables) |
| All 18 books of the same selection, 2.1 million words | the same file | Copyright has expired | D1.4, D1.5 (measured tables) |
| GloVe vectors, 50 numbers, 400,000 words (Pennington, Socher, Manning 2014) | `github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz`, checked with SHA-256 | Public domain (PDDL) | D1.5, D1.7, D1.8 (notebooks) |
| Universal Declaration of Human Rights in many languages | `raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/udhr2.zip` | Public domain | D1.6 (notebook) |
| State of the Union addresses 1945–2006, 65 speeches (collected by Kathleen Ahrens) | `raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/state_union.zip` | Public domain | D1.7 (notebook) |
| SMS Spam Collection, 5,574 messages, 747 of them spam (Almeida, Gómez Hidalgo, UCI). Some of the spam is obscene: skip it when printing | `raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/5339710562cc46c4a32a369d63f1e8751a18a54e/data/sms.tsv` | CC BY 4.0 (UCI) | D1.8 |
| Bike Sharing, 731 days in Washington, D.C. (Fanaee-T, Gama 2013, UCI) | `raw.githubusercontent.com/christophM/interpretable-ml-book/8f470c85e5ed4ebd69de74425cb9832f1bdc25eb/data/bike-sharing-daily.csv` | CC BY 4.0 (UCI) | B2.7 |

## 4. Data detective problems
The learner gets a real table and has to *find* what's wrong: missing values (also hidden ones such as `999` or `"unknown"`), duplicates, wrong labels, columns that nobody can know in advance (leaks), a split that isn't honest. Don't say how many mistakes there are if that gives the answer away. The output is a short report.

## 5. Beat the baseline
Always measure a simple model first and show its result: *"Logistic regression gets 78%. Can you get more than 82%?"* Check it with a range. The goal has to be reachable: solve it yourself with at least 3 random starts, and set the limit below your worst result. If the large model is not better, say so.

## 6. Helpful messages
A test shouldn't only say that something is wrong, but what it looks like: `"the mean of 1, 2, 3, 4, 11, 15 is 6. Is the small last batch counted correctly?"`. For each problem, think of the three most frequent mistakes, and write a message for each. Don't give away the solution.

To do (component): an optional explanation for each wrong option in choice questions.

## 7. Projects
One at the end of each module, as its own chapter: a real dataset, an open question, a baseline, an honest split, and a short report that the learner can show to others. Parts: look at the data, clean them, baseline, own model, judge it, write down what it can't do.

## 8. Hidden test data (not built yet)
Learners get examples *without* the answers, and hand in a file with their predictions. The server compares them, and shows a score. What the component has to take care of: the answers never reach the browser, a limited number of attempts per day, and a second hidden half that's only used at the end.

## How work is delivered
- One chapter = one commit = one patch. Never combine chapters.
- Nobody pushes or opens a pull request without asking the owner.
- The Python scripts in `scripts/content/` write the JSON. For a *new* chapter, change the script, and not the JSON. Finished chapters have been edited by hand since then: see "Careful" in `docs/CURRICULUM.md`.
- Hard topics get the room they need: about 3,400 to 4,400 words in Understand, and 9 to 10 worked examples.
