"""Checks for the saved research artifacts and inference implementation."""
import hashlib
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import research as r


class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_manifest(self):
        manifest=r.table('output_manifest','experimental_metadata')
        self.assertEqual(len(manifest),285)
        with zipfile.ZipFile(r.ART/'outputs.zip') as outputs, zipfile.ZipFile(r.ART/'checkpoints.zip') as checkpoints:
            self.assertIsNone(outputs.testzip()); self.assertIsNone(checkpoints.testzip())
            for row in manifest.itertuples(index=False):
                path=row.file.replace('\\','/')
                if path.startswith('outputs/'): raw=outputs.read(path)
                elif path.startswith('checkpoints/'): raw=checkpoints.read(path)
                else: raw=(r.ART/Path(path).name).read_bytes()
                self.assertEqual(len(raw),row.bytes,path)
                self.assertEqual(hashlib.sha256(raw).hexdigest(),row.sha256,path)

    def test_sequences_and_masks(self):
        s=r.sequences(); m=r.masks()
        self.assertEqual(s['development'].shape,(7352,128,9))
        self.assertEqual(s['test'].shape,(2947,128,9))
        self.assertEqual(set(s['test_labels']),set(range(6)))
        self.assertFalse(set(s['test_subjects'])&set(s['development_subjects']))
        self.assertEqual(m['masks'].shape,(41,2947,128))
        np.testing.assert_array_equal(m['subject'],s['test_subjects'])
        for i,rate in enumerate(m['rate']):
            self.assertTrue(np.all((~m['masks'][i]).sum(axis=1)==round(128*rate/100)))

    def test_all_models_against_archived_predictions(self):
        s=r.sequences(); m=r.masks(); ids=np.linspace(0,2946,64,dtype=int)
        z=np.broadcast_to(s['test'][ids],(41,64,128,9)).reshape(-1,128,9).copy()
        mask=m['masks'][:,ids,:].reshape(-1,128)
        for arch in r.ARCHS:
            for strategy in r.STRATEGIES:
                for seed in r.metadata('experiment_config')['settings']['train_seeds']:
                    model_id=f'{arch}_{strategy}_{seed}'
                    p=np.concatenate([r.predict(arch,strategy,seed,z[i:i+256],mask[i:i+256]) for i in range(0,len(z),256)])
                    self.assertEqual(p.shape,(41*64,6))
                    np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6)
                    expected=r.saved_predictions(model_id)[:,ids].reshape(-1)
                    np.testing.assert_array_equal(p.argmax(axis=1),expected,err_msg=model_id)

    def test_csv_and_new_masks(self):
        p=r.preprocessing(); z=r.sequences()['test'][0]
        frame=pd.DataFrame(z*p['final_std']+p['final_mean'],columns=r.CHANNELS)
        np.testing.assert_allclose(r.standardize_uploaded(frame),z,atol=1e-5)
        for pattern in ['random','continuous']:
            for rate in range(76):
                mask=r.create_mask(pattern,rate,1021)
                self.assertEqual(int((~mask).sum()),round(128*rate/100))
                if pattern=='continuous' and (~mask).any():
                    ids=np.flatnonzero(~mask); self.assertEqual(ids[-1]-ids[0]+1,len(ids))
                x=r.make_input(z,mask)
                self.assertEqual(x.shape,(128,10)); self.assertTrue(np.all(x[~mask,:9]==0)); np.testing.assert_array_equal(x[:,9],mask)
        with self.assertRaises(ValueError): r.standardize_uploaded(frame.iloc[:5])
        with self.assertRaises(ValueError): r.standardize_uploaded(frame.assign(body_acc_x=np.nan))


if __name__=='__main__': unittest.main()
