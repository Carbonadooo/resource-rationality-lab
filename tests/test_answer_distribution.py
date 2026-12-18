"""Answer-distribution scoring without a model: mocked next-token probabilities."""
import math
import unittest
from unittest.mock import patch

from vat import answer_distribution as scorer


def reply(probs):
    return {"logprobs": [{"top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in probs.items()]}]}


class AnswerDistributionTests(unittest.TestCase):
    def test_tree_is_ascending_and_renormalized(self):
        """Illegal tokens are dropped and each level is renormalized over legal switches."""
        # Root: legal first switches 0-2; "x" and "3" are illegal and ignored.
        replies = {'{"action": "guess ': {"0": .4, "1": .4, "3": .1, "x": .1},
                   '{"action": "guess 0 ': {"1": .5, "2": .25, "3": .25},
                   '{"action": "guess 1 ': {"2": .5, "3": .5, "0": .5},
                   '{"action": "guess 2 ': {"3": 1.0}}

        def fake(route, payload):
            return reply(replies[payload["messages"][-1]["content"]])

        settings = dict(model="m", think=False, options={})
        with patch.object(scorer.local, "request", side_effect=fake):
            probs, legal = scorer.distribution([{"role": "user", "content": "p"}, {"role": "assistant"}],
                                               settings, 2, "digits")
        self.assertEqual(set(probs), {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)})
        self.assertEqual(probs[2, 3], 0)
        self.assertAlmostEqual(sum(probs.values()), 1)
        self.assertAlmostEqual(probs[0, 1], .5 * .5)
        self.assertAlmostEqual(probs[1, 2], .5 * .5)
        self.assertAlmostEqual(legal, .8)

    def test_posterior(self):
        post = scorer.posterior("and", [((1, 1, 0, 0), 1)])
        self.assertEqual(post, {(0, 1): 1.0})
        self.assertAlmostEqual(scorer.entropy(scorer.posterior("and", []).values()), math.log2(6))
