import json
import unittest

import numpy as np

from bayesian_frontiers import (Ledger, WorldModel, HERE, entropy, posterior,
                                probability, mutual_information, rankings, policies)
from bayesian_scenarios import diagnostics, generate


class BayesianTests(unittest.TestCase):
    def test_prior(self):
        for counts, expected in [((0,0),.5),((1,0),2/3),((0,1),1/3),((1,1),.5)]:
            self.assertAlmostEqual(posterior(counts),expected)
        for prior in [(0,1),(-1,2),(1,float("nan"))]:
            with self.assertRaises(ValueError):
                posterior((0,0),prior)

    def test_physical_and_directional(self):
        l = Ledger()
        for _ in range(20):
            l.observe("A","E",True,"B")
        l.observe("B","W",True,"A")
        self.assertEqual(l.counts()["physical"],(1,0))
        self.assertEqual(l.counts()["directional"],(2,0))
        self.assertEqual(l.counts()["attempts"],(21,0))
        l.observe("A","N",True,"B")
        self.assertEqual(l.counts()["physical"],(2,0))

    def test_locks(self):
        l = Ledger()
        l.observe("A","E",True,"B")
        l.observe("B","W",False)
        self.assertEqual(l.counts()["physical"],(0,1))
        self.assertEqual(l.counts()["first"],(1,0))
        self.assertEqual(l.counts()["reverse"],(0,1))
        for _ in range(10):
            l.observe("B","W",True,"A")
        self.assertEqual(l.counts()["physical"],(1,0))

    def test_unresolved_then_paired(self):
        l = Ledger()
        l.observe("B","W",False)
        l.observe("A","E",True,"B")
        self.assertEqual(l.counts()["first"],(0,1))
        self.assertEqual(l.counts()["physical"],(1,0))
        self.assertEqual(l.counts()["unknown"],(1,1))

    def test_bits(self):
        np.testing.assert_allclose(entropy(np.array([0,.5,1,.25])),[0,1,0,.81127812446])
        self.assertAlmostEqual(entropy(.2),entropy(.8))
        self.assertEqual(posterior((0,0)),posterior((99,99)))
        self.assertGreater(mutual_information((0,0)),mutual_information((99,99)))
        self.assertAlmostEqual(mutual_information((0,0)),1-1/(2*np.log(2)))

    def test_controls_and_diagnostics(self):
        x,_ = generate("development",8)
        rankings(x)
        for h,case,x in diagnostics():
            order = rankings(x)
            if h=="entropy_test" and case=="uncertainty":
                np.testing.assert_allclose(probability(x,"context"),[.5,.9])
                self.assertEqual(order["contextual_expected"][0],1)
                self.assertEqual(order["contextual_entropy"][0],0)
            if h=="uniform" and case=="detour":
                self.assertEqual(order["production"][0],1)
                self.assertEqual(order["global_entropy"][0],0)

    def test_deterministic_generation_and_control(self):
        from evaluate_bayesian import metrics
        x,y = generate("heldout",6)
        x2,y2 = generate("heldout",6)
        np.testing.assert_array_equal(y,y2)
        for name in x:
            np.testing.assert_array_equal(x[name],x2[name])
        self.assertTrue((metrics(y,x["D"])["regret"]>=0).all())
        for method in ("physical","attempts","directional","first"):
            p = probability(x,method)
            self.assertTrue((p==p[:,0,None]).all())
            for eta in (0,.25,.5,1,2):
                from bayesian_frontiers import order
                g,d = x["G"],x["D"]
                np.testing.assert_array_equal(order(eta*entropy(p)+p*g-.5*d,g,d),
                                              order(g-.5*d/p,g,d))

    def test_replay_isolation(self):
        from evaluate_bayesian import replay
        rows,scores = replay()
        self.assertEqual(len(rows),23)
        self.assertEqual(len(scores),16)
        self.assertEqual((rows[-1]["open"],rows[-1]["blocked"]),(5,1))
        self.assertEqual(rows[-1]["physical"],.75)
        self.assertEqual(rows[-1]["first"],.875)
        self.assertAlmostEqual(rows[-1]["attempts"],16/18)
        self.assertEqual(rows[-1]["global_entropy"],"R4 S")
