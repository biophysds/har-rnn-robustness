from pathlib import Path
from io import BytesIO
from functools import lru_cache
import json
import zipfile
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
ARCHS = ['SimpleRNN', 'LSTM', 'GRU']
STRATEGIES = ['clean', 'augmented']
CLASSES = ['Walking', 'Upstairs', 'Downstairs', 'Sitting', 'Standing', 'Lying down']
CHANNELS = [f'{s}_{a}' for s in ['body_acc', 'body_gyro', 'total_acc'] for a in 'xyz']
COLORS = dict(zip(ARCHS, ['#4477AA', '#228833', '#AA3377']))
COLORS.update({'SVM-original': '#667085', 'SVM-gap': '#CCBB44'})


def read_member(name, archive='outputs.zip'):
    with zipfile.ZipFile(ART / archive) as z:
        return z.read(name)


def members(archive='outputs.zip'):
    with zipfile.ZipFile(ART / archive) as z:
        return sorted(n for n in z.namelist() if not n.endswith('/'))


@lru_cache(maxsize=48)
def table(name, folder='tables'):
    return pd.read_csv(BytesIO(read_member(f'outputs/{folder}/{name}.csv')))


@lru_cache(maxsize=8)
def metadata(name):
    return json.loads(read_member(f'outputs/experimental_metadata/{name}.json'))


@lru_cache(maxsize=1)
def sequences():
    with np.load(ART / 'standardized_sequences.npz', allow_pickle=False) as f:
        result = {k: f[k] for k in f.files}
    assert str(result['run_id']) == metadata('experiment_config')['run_id']
    return result


@lru_cache(maxsize=1)
def preprocessing():
    with np.load(ART / 'preprocessing.npz', allow_pickle=False) as f:
        result = {k: f[k] for k in f.files}
    assert str(result['run_id']) == metadata('experiment_config')['run_id']
    return result


@lru_cache(maxsize=1)
def masks():
    with np.load(BytesIO(read_member('outputs/experimental_metadata/test_masks.npz')), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


@lru_cache(maxsize=1)
def prediction_index():
    with np.load(BytesIO(read_member('outputs/predictions/predictions.npz')), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


@lru_cache(maxsize=40)
def saved_predictions(model_id):
    run = metadata('experiment_config')['run_id']
    with np.load(BytesIO(read_member(f'outputs/predictions/{run}/{model_id}.npz')), allow_pickle=False) as f:
        return f['predictions']


class RecurrentClassifier(nn.Module):
    def __init__(self, architecture, units, dropout):
        super().__init__()
        cls = {'SimpleRNN': nn.RNN, 'LSTM': nn.LSTM, 'GRU': nn.GRU}[architecture]
        self.recurrent = cls(10, units, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(units, 6)

    def forward(self, x):
        seq, _ = self.recurrent(x)
        return self.output(self.dropout(seq[:, -1, :]))


@lru_cache(maxsize=30)
def load_model(architecture, strategy, seed):
    config = metadata('experiment_config')
    model_id = f'{architecture}_{strategy}_{seed}'
    base = f"checkpoints/{config['run_id']}/{model_id}"
    info = json.loads(read_member(base + '.json', 'checkpoints.zip'))
    model = RecurrentClassifier(architecture, config['settings']['units'][architecture], info['dropout'])
    state = torch.load(BytesIO(read_member(base + '.pt', 'checkpoints.zip')), map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def create_mask(pattern, rate, seed):
    k = int(round(128 * rate / 100))
    if not 0 <= k <= 128:
        raise ValueError('Invalid missingness rate.')
    mask = np.ones(128, dtype=bool)
    if k:
        rng = np.random.default_rng(seed)
        if pattern == 'random':
            mask[np.argpartition(rng.random(128), k-1)[:k]] = False
        elif pattern == 'continuous':
            start = rng.integers(0, 129-k)
            mask[start:start+k] = False
        else:
            raise ValueError('Unknown missingness pattern.')
    return mask


def make_input(z, mask):
    z, mask = np.asarray(z, dtype=np.float32), np.asarray(mask, dtype=bool)
    if z.shape[-2:] != (128, 9) or z.shape[:-1] != mask.shape:
        raise ValueError('Expected 128 time steps and nine channels with a matching mask.')
    if not np.isfinite(z).all():
        raise ValueError('Non-finite sensor values.')
    return np.concatenate([z * mask[..., None], mask[..., None].astype(np.float32)], axis=-1)


@torch.inference_mode()
def predict(architecture, strategy, seed, z, mask):
    x = make_input(z, mask)
    if x.ndim == 2:
        x = x[None]
    return torch.softmax(load_model(architecture, strategy, seed)(torch.from_numpy(x)), dim=-1).numpy()


def standardize_uploaded(frame):
    if list(frame.columns) != CHANNELS or frame.shape != (128, 9):
        raise ValueError('CSV must have exactly 128 rows and the nine named columns in the stated order.')
    x = frame.to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError('CSV contains missing or non-finite values.')
    p = preprocessing()
    z = (x - p['final_mean']) / p['final_std']
    if not np.isfinite(z).all():
        raise ValueError('Standardization produced non-finite values.')
    return z
