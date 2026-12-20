"""Explicit opt-in to trusted training state, separate from inference weights."""

import pickle
import re

from ..physics16 import FORMAT
from .checkpoint_atomic import _validate_payload
from .checkpoint_io import load_checkpoint_file, load_weights


def add_resume_flag(parser):
    parser.add_argument('--resume', action='store_true',
                        help='Resume only your own trusted full training state in --output. '
                             'Backbone state uses pickle and may execute code. Never use downloaded state.')


def _check_head(state, urban):
    common = {'step', 'history', 'best', 'optimizer'}
    required = ({'last', 'milestones', 'losses_log', 'manifest_hash', 'identity'}
                if urban else {'head', 'config'})
    if not isinstance(state, dict) or not (common | required) <= state.keys():
        raise ValueError('Expected a complete head training state, not prediction weights.')
    step = state['step']
    history = state['history']
    best = state['best']
    if (type(step) is not int or step < 1 or not isinstance(history, list) or not history
            or history[-1]['step'] != step or not best['head_state_dict']
            or not 1 <= best['step'] <= step or not state['optimizer']['param_groups']
            or not state['optimizer']['state']):
        raise ValueError('Invalid head training step, history, best snapshot or optimizer.')
    if urban:
        if (state['last']['step'] != step or not state['last']['head_state_dict']
                or not isinstance(state['milestones'], dict) or len(state['losses_log']) != step
                or state['losses_log'][-1]['step'] != step or not state['manifest_hash']):
            raise ValueError('Incomplete UrbanSAR head training state.')
    elif not state['head'] or best['config'] != state['config']:
        raise ValueError('Incomplete AIR head training state.')


def training_state(output, kind, resume, *, experiment=None):
    """Check this trainer's output names before dataset preparation or other writes."""
    backbone = kind == 'backbone'
    if not backbone and kind not in ('urban_head', 'air_head'):
        raise ValueError('Unknown trainer.')
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(f'Expected an output directory: {output}')
    if backbone:
        directory = output / 'Weight'
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError('Use a regular local directory for Weight.')
        path = directory / 'PCNet-last.pth'
        names = ('config.json', 'sampling.json', 'numerical_backend.json', 'failure.json', 'history.jsonl')
        pattern = r'PCNet-(?:last|best|best-through-E[0-9]{3,})\.pth'
    else:
        directory = output
        path = output / ('head_resume.pth' if kind == 'urban_head' else 'state.pth')
        names = ('config.json', 'samples.json', 'history.json')
        if kind == 'urban_head':
            names += ('train_losses.csv',)
            pattern = r'head_(?:resume|best|last|best_through_step[0-9]{5,})\.pth'
        else:
            pattern = r'(?:state|head_best|head_step_[0-9]{5,})\.pth'

    if not resume:
        occupied = [output / name for name in names]
        if directory.is_dir():
            occupied.extend(p for p in directory.iterdir() if re.fullmatch(pattern, p.name, re.I))
        for item in occupied:
            if item.exists() or item.is_symlink():
                raise FileExistsError(f'Existing training output {item}. Choose a new --output or '
                                      'use --resume only for your own trusted full training state.')
        return None

    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f'--resume requires your own complete local training state at {path}.')
    try:
        if backbone:
            # Only the full backbone state needs NumPy RNG deserialization.
            state = load_checkpoint_file(path, map_location='cpu')
            _validate_payload(state, experiment)
            if state['format'] != FORMAT or state.get('phase') != 'g':
                raise ValueError('Incorrect backbone checkpoint format or training phase.')
            rng = state['rng_state']
            if (state['completed_epoch'] < 1 or not {'python', 'numpy', 'torch', 'generators'} <= rng.keys()
                    or not {'split', 'train', 'loader_validation'} <= rng['generators'].keys()
                    or not state['optimizer_state_dict']['state'] or not state['optimizer_state_dict']['param_groups']):
                raise ValueError('Incomplete optimizer or random generator state.')
        else:
            state = load_weights(path)
            _check_head(state, kind == 'urban_head')
        return state
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, AttributeError,
            EOFError, pickle.UnpicklingError) as error:
        raise ValueError(f'--resume requires a complete matching training state at {path}: {error}') from error
