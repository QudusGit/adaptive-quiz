"""Elo rating engine for the adaptive quiz. Plain Python, no Flask."""
import math


def predict(theta, d, k):
    """Chance that a student with rating theta answers a question of
    difficulty d correctly, when the question has k options.
    Equation 3: P = 1/k + (1 - 1/k) * sigmoid(theta - d)
    """
    x = theta - d
    sigmoid = 1 / (1 + math.exp(-x))    # the negative of x
    return 1/k + (1 - 1/k) * sigmoid    # what's left after 1/k, in brackets


def step_size(n, a=1.0, b=0.05):
    """How far a rating moves after an answer, given n answers so far.
    Equation 4: K(n) = a / (1 + b*n)
    """
    return a / (1 + b*n)


def update(theta, d, correct, k, n_student, n_question):
    """Return (new_theta, new_d) after one answer.
    correct is 1 or 0.
    Equation 2: theta' = theta + K(n_student) * (correct - P)
                d'     = d     + K(n_question) * (P - correct)
    """
    p = predict(theta, d, k)
    new_theta = theta + step_size(n_student) * (correct - p)
    new_d = d + step_size(n_question) * (p - correct)
    return new_theta, new_d


def select_next(theta, unanswered, target=0.75):
    """From a list of (question_id, d, k), return the question whose
    predicted success is closest to the target (Algorithm 1).
    Return None if the list is empty.
    """
    if not unanswered:
        return None

    best = None
    best_gap = float('inf')            # start with something any real gap will beat
    for question in unanswered:
        q_id, d, k = question
        gap = abs(predict(theta, d, k) - target)
        if gap < best_gap:
            best_gap = gap
            best = question
    return best


if __name__ == "__main__":
    print(predict(0, 0, 4))    # should be 0.625
    print(predict(-10, 10, 4)) # should be just above 0.25
    print(step_size(0))     # should be 1.0
    print(step_size(20))    # should be 0.5
    print(update(0, 0.5, 1, 4, 0, 10))   # about (0.4668, 0.1888)
    print(update(0, 0.5, 0, 4, 0, 10))   # about (-0.5332, 0.8554)
    bank = [(1, -1, 4), (2, 0, 4), (3, 1.5, 4)]
    print(select_next(0, bank))          # should be (1, -1, 4)
    print(select_next(0, []))            # should be None