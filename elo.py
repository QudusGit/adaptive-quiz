"""Elo rating engine for the adaptive quiz. Plain Python, no Flask."""
import math


def predict(theta, d, k):
    """Chance that a student with rating theta answers a question of
    difficulty d correctly, when the question has k options.
    Equation 3: P = 1/k + (1 - 1/k) * sigmoid(theta - d)
    """
    x = theta - d
    sigmoid = 1 / (1 + math.exp(-x))   # the negative of x
    return 1/k + (1 - 1/k) * sigmoid          # what's left after 1/k, in brackets


def step_size(n, a=1.0, b=0.05):
    """How far a rating moves after an answer, given n answers so far.
    Equation 4: K(n) = a / (1 + b*n)
    """
    # TODO


def update(theta, d, correct, k, n_student, n_question):
    """Return (new_theta, new_d) after one answer.
    correct is 1 or 0.
    Equation 2: theta' = theta + K(n_student) * (correct - P)
                d'     = d     + K(n_question) * (P - correct)
    """
    # TODO


def select_next(theta, unanswered, target=0.75):
    """From a list of (question_id, d, k), return the question whose
    predicted success is closest to the target (Algorithm 1).
    Return None if the list is empty.
    """
    # TODO


if __name__ == "__main__":
    print(predict(0, 0, 4))    # should be 0.625
    print(predict(-10, 10, 4)) # should be just above 0.2