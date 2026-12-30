# Reference solution for the A5.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import re


def tokenize(message):
    return set(re.findall(r"[a-z']+", message.lower()))


def word_likelihoods(messages, labels, word, alpha=1):
    word = word.lower()
    out = []
    for cls in (1, 0):
        group = [m for m, y in zip(messages, labels) if y == cls]
        hits = sum(word in tokenize(m) for m in group)
        out.append((hits + alpha) / (len(group) + 2 * alpha))
    return tuple(out)


def bayes_update(prior, p_spam, p_ham):
    joint_spam = prior * p_spam
    joint_ham = (1 - prior) * p_ham
    return joint_spam / (joint_spam + joint_ham)


def spam_score(messages, labels, word, prior=None):
    if prior is None:
        prior = sum(labels) / len(labels)
    return bayes_update(prior, *word_likelihoods(messages, labels, word))


def score_words(messages, labels, words, prior=None):
    belief = sum(labels) / len(labels) if prior is None else prior
    for w in words:
        belief = bayes_update(belief, *word_likelihoods(messages, labels, w))
    return belief
