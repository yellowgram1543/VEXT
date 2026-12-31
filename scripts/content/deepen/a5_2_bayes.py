"""
Deepens A5.2 Bayes: several hypotheses, dependent evidence, explaining away, Simpson, zero priors, logarithms, decisions.

Run from the repo root:  python3 scripts/content/deepen/a5_2_bayes.py
"""
from deepen_kit import *  # noqa: F403

import math

# the broken chai machine: fuse, plug, heating element
prior, dark, burnt = (0.5, 0.3, 0.2), (0.9, 0.8, 0.1), (0.3, 0.05, 0.4)
w1 = [a * b for a, b in zip(prior, dark)]
w2 = [a * b for a, b in zip(w1, burnt)]
assert near(sum(w1), 0.71) and [round(v / sum(w1), 2) for v in w1] == [0.63, 0.34, 0.03]
assert near(sum(w2), 0.155) and [round(v / sum(w2), 2) for v in w2] == [0.87, 0.08, 0.05]
assert near(0.1 / 0.19, 0.526, 0.001)
assert near(1 / (1 + math.exp(-2)), 0.881, 0.001)
PRIOR = []
for name, p in (("1 in 1,000", 0.001), ("1 in 100", 0.01), ("1 in 10", 0.1), ("1 in 2", 0.5)):
    PRIOR.append([name] + [f"{100 * p * 19 ** k / (p * 19 ** k + 1 - p):.1f}%" for k in (1, 2, 3)])
print(*PRIOR, sep="\n")
hit, false = 60 * 0.98, 1140 * 0.02
assert near(hit, 58.8) and near(false, 22.8) and near(hit / (hit + false), 0.721, 0.001) and near(1 - 0.98 ** 10, 0.183, 0.001)

CODE_GRID = """# What share of the customers likes ginger? Eleven hypotheses: 0%, 10%, ... 100%.
shares = [i / 10 for i in range(11)]
belief = [1 / 11] * 11                                        # at first: no idea
answers = 'yyn yynyyy nyyyynyyyy'                             # what the customers say, day by day

def show(title):
    print(title)
    for s, b in zip(shares, belief):
        print(f'  {s:>4.0%} {b:.3f} ' + '#' * round(40 * b))

show('before the first question')
for day in answers.split():
    for a in day:
        weights = [b * (s if a == 'y' else 1 - s) for b, s in zip(belief, shares)]     # prior x likelihood
        belief = [w / sum(weights) for w in weights]                                   # divide by the evidence
    show(f'after "{day}"')
print('P(the next one says yes) =', round(sum(b * s for b, s in zip(belief, shares)), 3))"""

CODE_COPY = """import numpy as np
rng = np.random.default_rng(0)
n = 200_000

def report(truth, says):                                      # right in 80% of the cases
    return np.where(rng.random(n) < 0.8, truth, ~truth)

def posterior(prior, ratios):
    log_odds = np.log(prior / (1 - prior)) + np.sum(np.log(ratios))   # add logarithms, never multiply long lists
    return 1 / (1 + np.exp(-log_odds))

late = rng.random(n) < 0.2                                    # the truck is late on 20% of the days
first = report(late, 1)
independent = report(late, 2)                                 # a second person looks for himself
copied = first                                                # a second person repeats what the first one said
claim = posterior(0.2, [0.8 / 0.2, 0.8 / 0.2])
print(f'two times "late", by the formula: {claim:.2f}')
print(f'  really late, if both looked:    {late[first & independent].mean():.2f}')
print(f'  really late, if one copied:     {late[first & copied].mean():.2f}')"""

c = Chapter("probability", "02-sum-product-bayes")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
Three short rules, and nearly everything in machine learning stands on them. Reading them takes ten minutes. Using them correctly takes practice, and that's what most of this chapter is for.

1. **Tables:** joint, marginal, conditional.
2. **The rules:** product, sum, Bayes.
3. **Knowing one tells you nothing about the other:** independence, and its traps.
4. **Updating a belief,** again and again, with several explanations.
5. **From the belief to a decision,** and how to calculate all this on a computer.

You need A5.1. A good place for a break is after part 3."""))
c.after("u-independent",
    worked("u-we-explain", "Two independent things that suddenly aren't", [
        ("The situation", r"The stall is closed in two cases only: there's a festival ($10\%$ of the days), or Meena is ill ($10\%$). The two have nothing to do with each other."),
        ("How often is it closed?", r"$1 - 0.9 \cdot 0.9 = 0.19$."),
        ("It's closed. Is she ill?", r"$P(\text{ill} \mid \text{closed}) = \frac{0.1}{0.19} \approx 0.53$. (If she's ill, it's closed for sure.)"),
        ("You hear festival music", r"$P(\text{ill} \mid \text{closed, festival}) = 0.1$. Back to where we were! The festival already explains everything."),
        ("What's strange about it", r"Festival and illness are independent. But *as soon as you know that the stall is closed*, news about the one changes your belief in the other. This is called **explaining away**."),
        ("And the other way round", r"Two things can be dependent, and become independent when you know a third: umbrellas and wet streets, once you know whether it's raining. That's [[conditional independence]].")],
        "Independence isn't a property of two events alone. It depends on what you already know."),
    compare("u-simpson", "Which courier is better? On time / all orders", ["Courier", "Near", "Far", "All together"], [["A", "19 / 20 = **95%**", "56 / 80 = **70%**", "75 / 100 = 75%"], ["B", "72 / 80 = 90%", "12 / 20 = 60%", "84 / 100 = **84%**"]]),
    callout("u-simpson-note", "warning", "Simpson's paradox", r"""
Courier A is better on short distances *and* on long ones. And worse overall! That's no calculating error. Look at the weights in the sum rule:

$$P(\text{on time} \mid A) = 0.95 \cdot 0.2 + 0.70 \cdot 0.8 = 0.75$$

$$P(\text{on time} \mid B) = 0.90 \cdot 0.8 + 0.60 \cdot 0.2 = 0.84$$

A gets the difficult orders. **Before you compare two totals, ask what they're made of.** This happens with real data all the time: hospitals (the best one gets the worst cases), advertisements, models on different groups of customers.

Which of the two numbers is the right one? Here it's the one *per distance*, because the distance was given to the courier, and wasn't his doing. The table alone can't tell you that. You have to know how it came about."""))
c.after("u-we-second",
    compare("u-table-prior", "The same test (95% / 5%), again and again: belief after …", ["How common it is", "1 positive", "2 positives", "3 positives"], PRIOR),
    worked("u-we-three", "Three explanations and two clues", [
        ("The chai machine is broken", r"From experience: the fuse $50\%$, the plug $30\%$, the heating element $20\%$."),
        ("Clue 1: the light is off", r"This happens with probability $0.9$ (fuse), $0.8$ (plug), $0.1$ (element)."),
        ("Prior times likelihood", r"$0.45, \; 0.24, \; 0.02$. Together $0.71$."),
        ("Divide by the sum", r"$0.63, \; 0.34, \; 0.03$. The element is practically out."),
        ("Clue 2: it smells burnt", r"Probability $0.3, \; 0.05, \; 0.4$. Weights: $0.135, \; 0.012, \; 0.008$. Together $0.155$. Belief: $0.87, \; 0.08, \; 0.05$."),
        ("Did you notice?", r"You could have waited with the dividing until the end. The *order* of the clues doesn't matter, either."),
        ("What we've assumed", r"That smell and light are independent *if you know the cause*. That's the assumption of the naive Bayes classifier (B3.2).")],
        "Three columns: prior, likelihood, product. Then divide by the sum. This works for 3 hypotheses and for 3,000."),
    worked("u-we-copy", "Two witnesses, or one witness and his echo?", [
        ("The question", r"Is the milk truck late? It is on $20\%$ of the days: odds $1 : 4$."),
        ("The first says yes", r"He's right $80\%$ of the time: ratio $\frac{0.8}{0.2} = 4$. Odds $4 : 4$, so $50\%$."),
        ("The second says yes, too", r"If he *looked himself*: odds $16 : 4$, so $80\%$."),
        ("But he only heard it from the first", r"Then he tells you nothing new. The belief stays at $50\%$."),
        ("In real life", r"Ten websites report the same news, and all of them copied it from one agency. Ten features of a data set measure nearly the same thing. If you multiply them all, you get $99.99\%$ certainty out of nothing.")],
        "Multiplying the ratios is only allowed for clues that are independent, given the hypothesis. Copied evidence makes you far too sure."))
c.after("u-odds",
    callout("u-zero", "warning", "Never say never: priors and likelihoods of 0", r"""
If the prior is $0$, the posterior is $0$, *no matter what you see*. $0$ times anything is $0$. Whoever says "impossible" can't learn any more. So only give $0$ to things that are logically impossible.

The same happens with counted likelihoods. The word *"festival"* hasn't appeared in any of 40 spam messages so far. Is its probability $\frac{0}{40} = 0$? Then *one single word* makes every message innocent, even if it's full of lottery wins.

The usual cure is to add a little to every count: $\frac{0 + 1}{40 + 2} \approx 0.024$. This is called *Laplace smoothing*. (Where this comes from, you'll see in A5.8.)"""),
    worked("u-we-log", "How a computer does it: with logarithms", [
        ("The problem", r"1,000 clues with likelihoods around $0.1$: the product is $10^{-1000}$. The smallest number of a computer is about $10^{-308}$. The result: $0$ for *every* hypothesis, and then $\frac00$."),
        ("Add instead of multiplying", r"$\log(\text{prior}) + \sum \log(\text{likelihood})$. Say that this gives $-1000$ for hypothesis 1 and $-1002$ for hypothesis 2."),
        ("Going back", r"$e^{-1000}$ is $0$ again on the computer. So subtract the largest first: $0$ and $-2$."),
        ("Why is this allowed?", r"It divides both weights by the same number. That cancels when you normalise."),
        ("The end", r"$e^0 = 1$ and $e^{-2} = 0.135$. Divided by $1.135$: $0.88$ and $0.12$ ✓.")],
        "Work with logarithms, subtract the largest one, then normalise. It's called the log-sum-exp trick, and every softmax does it."),
    worked("u-we-decide", "Part 5: From the belief to the decision", [
        ("The belief", r"This message is spam with probability $0.9$. Delete it?"),
        ("What do the mistakes cost?", r"Deleting an important message: 50 points. Leaving a spam message in the inbox: 1 point."),
        ("Delete", r"Expected cost: $0.1 \cdot 50 = 5$."),
        ("Keep", r"Expected cost: $0.9 \cdot 1 = 0.9$. So keep it, although it's *probably* spam!"),
        ("The threshold", r"Delete if $(1 - p) \cdot 50 < p \cdot 1$, so $p > \frac{50}{51} \approx 0.98$."),
        ("The division of labour", r"Bayes tells you what to *believe*. The costs tell you what to *do*. Never mix them, for example by bending the prior until the decision suits you.")],
        "The most probable answer isn't always the best action."))
c.after("r-code-table", runnable("r-code-grid", "Eleven hypotheses, and a belief that gets narrower every day", CODE_GRID, ()))
c.after("r-code-test", runnable("r-code-copy", "The way you'd do it at work: check the formula with a simulation", CODE_COPY, ("numpy",)))
c.practices([
    ("calculator", r"A package is missing. It's at the post office ($60\%$), at the neighbour's ($30\%$) or stolen ($10\%$). You ring at the neighbour's, and nobody opens. That happens in half of all cases, whether he has the package or not. Then you look at the post office's website. It says *not here*. The website is right about packages that are there in $90\%$ of the cases, and it never invents one. What do you believe now? You could ask the neighbour again tomorrow (costs 5 minutes), or make a police report (costs 1 hour). What do you do?",
     r"""**Clue 1: nobody opens.** Likelihoods: $0.5, \; 0.5, \; 0.5$. The same for all three, so *nothing* changes: $0.6, \; 0.3, \; 0.1$. Only clues that are differently probable count.

**Clue 2: "not here".** If it's at the post office, the website says this in only $10\%$ of the cases. If it isn't there: always, so 1.

Weights: $0.6 \cdot 0.1 = 0.06$, $\; 0.3 \cdot 1 = 0.3$, $\; 0.1 \cdot 1 = 0.1$. Together $0.46$.

Belief: post office $0.13$, neighbour $0.65$, stolen $0.22$.

**What to do.** *Neighbour first:* 5 minutes, and with $65\%$ you're done. If he hasn't got it, the weights $0.06$ and $0.1$ remain: post office $0.375$, stolen $0.625$. Now the police report is worth thinking about, or first a phone call to the post office.

*Police first:* 1 hour, and with $78\%$ for nothing.

**What's to be learned:** the probability of theft has more than doubled ($0.1$ to $0.22$), although nobody has seen a thief. Because the other explanations have become weaker."""),
    ("help", r"**An open problem. There's no recipe this time.** A school wants to buy a program that recognises essays written by an AI. The company says: *\"98% accurate.\"* It finds $98\%$ of the AI essays, and it wrongly accuses $2\%$ of the honest ones. The school has 1,200 essays per term. The teachers guess that $5\%$ were written by an AI. The plan: *whoever is reported fails.* The headteacher asks you for advice. Calculate first, then advise. What would you want to know, and what would you suggest?",
     rf"""There isn't only one right answer. A good one starts with counting:

**The numbers.** $5\%$ of 1,200 is 60 AI essays. The program finds about 59 of them. Of the 1,140 honest ones, it reports $2\%$: about **23**. So 82 reports, and only $\frac{{58.8}}{{81.6}} \approx 72\%$ of them are right. *More than one in four of those who fail is innocent.* Every term.

**And over time:** an honest pupil who hands in 10 essays is wrongly accused at least once with the probability $1 - 0.98^{{10}} \approx 18\%$. (If the mistakes are independent. More on this in a moment.)

**What I'd want to know:**
1. *Where does the 98% come from?* From the company's own essays? With which AI, and how old are they? With ours, the numbers may be quite different.
2. *Is the 2% the same for everybody?* That's the most important question! If the program finds simple, regular sentences suspicious, it'll accuse pupils who are still learning the language much more often. Then the mistakes aren't independent, either: always the same children are hit.
3. *Is the 5% true?* With $1\%$, only $33\%$ of the reports would be right, with $20\%$, $92\%$. A guess is behind every number here.
4. *How easy is it to trick?* Whoever changes a few words perhaps isn't found any more. Then the program catches the honest and misses the clever.

**What does a mistake cost?** Not noticing: somebody gets a grade that they didn't deserve. Accusing wrongly: a child fails for something they didn't do, and can't prove it. The second is far worse, so the threshold for *failing* would have to be near $99.9\%$. No report of this program can ever reach that alone.

**My suggestion:** don't buy it for this purpose. If at all, a report is a reason for a *conversation*: *"Tell me about your essay. Why did you choose this example?"* That's a second, independent clue, and a much better one than running the program twice. Even better: change the task. Drafts, writing in class, a short talk about the text.

**If they want to try it anyway:** first test it on 300 essays that are certainly honest (from five years ago, for example!), and count the false reports, separately for each group of pupils. That costs an afternoon, and answers questions 1 and 2.

If you only calculated the 72%, you've done the easier half. The harder one is to say what follows from it."""),
], keep=3)
assert near(0.6 * 0.1 + 0.3 + 0.1, 0.46) and near(0.3 / 0.46, 0.652, 0.001) and near(0.1 / 0.46, 0.217, 0.001) and near(0.06 / 0.16, 0.375)
assert near(0.0098 / (0.0098 + 0.0198), 0.331, 0.001) and near(0.196 / (0.196 + 0.016), 0.925, 0.001)
c.maths([
    (r"Three hypotheses with priors $0.2, 0.3, 0.5$ and likelihoods $0.9, 0.4, 0.1$. What's the posterior of the first one? (2 decimals)", "0.51", 0.006, r"$\frac{0.18}{0.18 + 0.12 + 0.05}$"),
    (r"Prior odds $1 : 9$. Two independent clues, each with the ratio $6$. What's the posterior probability? (2 decimals)", "0.8", 0.005, r"Odds $36 : 9 = 4$, so $\frac45$."),
    (r"Two events are independent, each with probability $0.2$. An alarm goes off if at least one happens. It goes off. How probable is the first event now? (2 decimals)", "0.56", 0.006, r"$\frac{0.2}{1 - 0.8^2} = \frac{0.2}{0.36}$"),
    (r"The log weights of two hypotheses are $-500$ and $-501$. What's the posterior of the first? (2 decimals, $e^{-1} \approx 0.368$)", "0.73", 0.006, r"$\frac{1}{1 + 0.368}$"),
], keep=5)
c.coding([
    ("Write `log_posterior(log_priors, log_likelihoods)`. `log_likelihoods[h]` is a list with the logarithms of all the clues for hypothesis `h`. Return the list of the posteriors. It has to work even if there are thousands of clues.",
     "import math\n\ndef log_posterior(log_priors, log_likelihoods):\n    # TODO\n    pass\n\nprint(log_posterior([math.log(0.5), math.log(0.5)], [[-1.0] * 1000, [-1.002] * 1000]))",
     "import math\n\ndef log_posterior(log_priors, log_likelihoods):\n    scores = [p + sum(row) for p, row in zip(log_priors, log_likelihoods)]\n    top = max(scores)\n    weights = [math.exp(s - top) for s in scores]\n    return [w / sum(weights) for w in weights]\n\nprint(log_posterior([math.log(0.5), math.log(0.5)], [[-1.0] * 1000, [-1.002] * 1000]))",
     "import math\n_r = log_posterior([math.log(0.5), math.log(0.5)], [[-1.0] * 1000, [-1.002] * 1000])\nassert _r is not None, 'nothing is returned yet'\nassert abs(sum(_r) - 1) < 1e-9 and abs(_r[0] - 1 / (1 + math.exp(-2))) < 1e-6\n_m = log_posterior([math.log(p) for p in (0.5, 0.3, 0.2)], [[math.log(0.9), math.log(0.3)], [math.log(0.8), math.log(0.05)], [math.log(0.1), math.log(0.4)]])\nassert abs(_m[0] - 0.135 / 0.155) < 1e-9, 'the broken chai machine'\nassert abs(log_posterior([0.0, 0.0], [[], []])[0] - 0.5) < 1e-12",
     ["Score: log prior plus the sum of the log likelihoods.", "Subtract the largest score before you use `math.exp`."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p in ("Several hypotheses: prior times likelihood for each one, then divide by the sum.", "Clues that were copied from each other mustn't be counted twice.", "Totals can mislead (Simpson): look at what they're made of.", "Bayes tells you what to believe, and the costs tell you what to do."):
    if p not in s:
        s.append(p)
c.save()
