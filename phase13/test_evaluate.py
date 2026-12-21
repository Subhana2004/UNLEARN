import json, unittest
from pathlib import Path
import numpy as np
from evaluate import SPLITS, REGIMES, CONDITIONS, N_PAIRS, design, scenario, digits_partitions

class PrivacyAuditTest(unittest.TestCase):
    def test_matched_groups_and_isolation(self):
        y=np.tile([0,1],300)
        for seed in range(12):
            groups=design(y,np.random.default_rng(seed));deleted,never,*_=groups
            self.assertTrue(np.array_equal(y[deleted],y[never]))
            self.assertEqual(len(set(np.concatenate(groups))),sum(map(len,groups)))
            self.assertEqual(len(deleted),N_PAIRS)
        self.assertEqual(len(set(sum([list(v) for v in SPLITS.values()],[]))),sum(map(len,SPLITS.values())))
    def test_real_partitions_and_simulation(self):
        parts=digits_partitions()
        self.assertEqual(sum(len(v[1]) for v in parts.values()),1797)
        for regime in REGIMES:
            result=scenario(regime,16000,parts['test'] if regime=='digits_parity' else None)
            self.assertEqual(sum(result['member']),N_PAIRS)
            self.assertLess(result['gap'],.002)
            for condition in CONDITIONS:
                arr=result['features'][condition]
                self.assertEqual(arr.shape,(2*N_PAIRS,18 if condition.endswith('history') else 5))
                self.assertTrue(np.isfinite(arr).all())
    def test_saved_metrics_reconcile(self):
        data=json.loads(Path(__file__).with_name('results.json').read_text())
        self.assertEqual(len(data['runs']),len(REGIMES)*len(CONDITIONS)*2*len(SPLITS['test']))
        for regime in REGIMES:
            for condition in CONDITIONS:
                for method in ('learned','loss_baseline'):
                    rows=[r for r in data['runs'] if (r['regime'],r['condition'],r['method'])==(regime,condition,method)]
                    self.assertEqual({r['seed'] for r in rows},set(SPLITS['test']))
                    stats=data['summary'][regime]['conditions'][condition][method]
                    for metric in ('auc','tpr','fpr'):
                        self.assertTrue(all(0<=r[metric]<=1 for r in rows))
                        self.assertAlmostEqual(stats[metric],np.mean([r[metric] for r in rows]))

if __name__=='__main__':unittest.main()
