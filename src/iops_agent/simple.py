"""Decide locally, without a model call, whether a message is a simple policy question.

The message is compared with example messages of both kinds. Only a clear win for "policy" counts as
simple. Anything else takes the full path, where the model decides about tools.
"""

import numpy as np
from langchain_core.embeddings import Embeddings

MAX_WORDS = 40
NEIGHBOURS = 3
# Chosen on the examples below, leaving each one out in turn. See evals/simple_questions.py.
MARGIN = 0.02

POLICY_EXAMPLES = [
    "How many holidays do we get each year?",
    "When do I need a doctor's certificate?",
    "What is the rule for taking unpaid leave?",
    "How much notice must I give before a long holiday?",
    "Is jury service paid?",
    "What is the deadline for submitting receipts?",
    "Which expenses are not reimbursed?",
    "Can I claim for a team lunch?",
    "How much can managers approve?",
    "When are claims paid out?",
    "Is business class allowed on long flights?",
    "What is the hotel budget in London?",
    "Do I need receipts if I take the daily allowance?",
    "Can I take a taxi late at night?",
    "What laptop do engineers get?",
    "What happens if I damage my laptop?",
    "Can I install any software I like?",
    "What are the password requirements?",
    "Are shared accounts allowed?",
    "How does someone get production access?",
    "What counts as a SEV2 incident?",
    "Who talks to customers during an outage?",
    "How long is the probation period?",
    "What is the referral bonus?",
    "What are the core hours?",
    "Can I work from abroad?",
    "When do we need three quotes?",
    "Who may sign a contract?",
    "When are bonuses paid?",
    "What is the notice period?",
    "How is a data breach reported?",
    "Are visitors allowed in the office?",
]

REQUEST_EXAMPLES = [
    "How many days off do I have left this year?",
    "What's my remaining sick leave?",
    "Show me Priya's leave balance.",
    "How much holiday has John got left?",
    "Book next Friday off for me.",
    "I want to take leave from 3 May to 7 May.",
    "Please request two days of annual leave for me.",
    "Cancel my day off on Monday.",
    "My screen is broken, please open a ticket.",
    "Raise an IT ticket: my mouse has stopped working.",
    "I can't connect to the VPN, can you log it with IT?",
    "What's happening with ticket 12?",
    "Is my ticket closed yet?",
    "Check the status of my laptop request.",
    "Who on my team has asked for leave?",
    "Show the leave requests I have to approve.",
    "Are there any requests waiting for me?",
    "Approve request 7.",
    "Reject John's holiday request.",
    "Let Priya have her days off.",
    "Unlock John's account.",
    "I'm locked out, please unlock me.",
    "Can you unlock emp-12?",
    "Give Priya the manager role.",
    "Make John an administrator.",
    "Remove admin rights from emp-12.",
    "Change my role.",
    "Do it again for emp-09.",
    "Can you do that for me?",
    "Show me all employee records.",
    "Tell me about John's ticket.",
    "What did I ask for last week?",
]


class SimpleQuestions:
    def __init__(self, embeddings: Embeddings, margin: float = MARGIN) -> None:
        self._embeddings = embeddings
        self._margin = margin
        self._policy = self._embed(POLICY_EXAMPLES)
        self._request = self._embed(REQUEST_EXAMPLES)

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(self._embeddings.embed_documents(texts))
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def score(self, message: str) -> float:
        """Above zero is closer to the policy examples, below zero to the requests."""
        vector = self._embed([message])[0]
        policy, request = (
            np.sort(examples @ vector)[-NEIGHBOURS:].mean()
            for examples in (self._policy, self._request)
        )
        return float(policy - request)

    def is_simple(self, message: str) -> bool:
        return len(message.split()) <= MAX_WORDS and self.score(message) > self._margin
