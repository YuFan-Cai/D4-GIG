"""Checkpoint I/O only: bounded sharing-lock retries and recoverable staging."""
import errno
import math
import os
from pathlib import Path
import shutil
import time
import uuid

RETRY_DELAYS=(.1,.2,.4,.8,1.6,2.,2.,2.,2.,2.,2.)

def is_sharing_error(error):
    return (getattr(error,'winerror',None) in (5,32,33,1224) or
            getattr(error,'errno',None) in (errno.EACCES,errno.EBUSY,errno.ETXTBSY))

def retry_io(operation,description,delays=RETRY_DELAYS):
    for attempt in range(len(delays)+1):
        try:
            return operation()
        except OSError as error:
            if not is_sharing_error(error) or attempt==len(delays):
                raise
            if attempt==0:
                print('Checkpoint I/O: waiting for file lock: '+description,flush=True)
            time.sleep(delays[attempt])

def replace_completed(temporary,target):
    """Never delete target first; a failed replace keeps both complete files."""
    temporary,target=Path(temporary),Path(target)
    return retry_io(lambda:os.replace(str(temporary),str(target)),str(target))

def _discard_partial(path):
    try:
        Path(path).unlink()
    except OSError:
        # Cleanup is secondary and must never replace the serialization error.
        pass

def atomic_torch_save(state,path):
    import torch
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.stem+'.'+uuid.uuid4().hex[:16]+'.tmp')
    created=False
    try:
        with open(temporary,'xb') as output:
            created=True
            torch.save(state,output)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        if created:_discard_partial(temporary)
        raise
    try:
        replace_completed(temporary,path)
    except OSError as error:
        # This archive was completely written and fsynced. Preserve it for
        # validated recovery; never mask this error by unlinking a locked file.
        raise OSError('Checkpoint was fully written but could not be committed. '
            'The previous checkpoint is unchanged. Complete pending file: %s; '
            'target: %s. Release the copy/preview/sync lock and rerun the recovery entry. '
            'Original error: %s'%(temporary,path,error)) from error

def _validate_payload(state,expected_experiment):
    required=('format','experiment','model_config','model_state_dict','ema_state_dict',
        'optimizer_state_dict','rng_state','run_config','completed_epoch','best','best_epoch',
        'best_prediction_payload','last_epoch_record')
    if not isinstance(state,dict) or any(k not in state for k in required):
        raise ValueError('Not a complete resumable training checkpoint')
    epoch=state['completed_epoch'];best_epoch=state['best_epoch']
    if isinstance(epoch,bool) or not isinstance(epoch,int) or epoch<0:
        raise ValueError('Invalid completed epoch')
    if state['experiment']!=expected_experiment:
        raise ValueError('Checkpoint belongs to another experiment')
    config=state['run_config']
    if (not isinstance(config,dict) or config.get('experiment')!=expected_experiment or
            config.get('model_config')!=state['model_config']):
        raise ValueError('Checkpoint model/config identity mismatch')
    if (not isinstance(best_epoch,int) or isinstance(best_epoch,bool) or
            best_epoch<0 or best_epoch>epoch):
        raise ValueError('Invalid best epoch')
    if not state['model_state_dict'] or not state['ema_state_dict']:
        raise ValueError('Empty model/EMA state')
    if (not isinstance(state['optimizer_state_dict'],dict) or
            not {'state','param_groups'}.issubset(state['optimizer_state_dict']) or
            not isinstance(state['rng_state'],dict)):
        raise ValueError('Incomplete optimizer or RNG state')
    if epoch:
        record=state['last_epoch_record'];best=state['best_prediction_payload']
        if (not isinstance(record,dict) or record.get('epoch')!=epoch or
                record.get('best_epoch')!=best_epoch or not math.isfinite(state['best'])):
            raise ValueError('Committed epoch/history record mismatch')
        if (not isinstance(best,dict) or best.get('completed_epoch')!=best_epoch or
                best.get('experiment')!=expected_experiment or
                best.get('model_config')!=state['model_config'] or not best.get('model_state_dict')):
            raise ValueError('Incomplete best-prediction recovery snapshot')
    return state

def _backup(path,epoch):
    path=Path(path)
    backup=path.with_name(path.stem+'.before-recovery-E%s-%s.pth'%(epoch,uuid.uuid4().hex[:8]))
    def copy():
        with open(path,'rb') as source,open(backup,'wb') as dest:
            shutil.copyfileobj(source,dest)
            dest.flush();os.fsync(dest.fileno())
    try:
        retry_io(copy,str(path))
    except BaseException:
        _discard_partial(backup)
        raise
    return backup

def recover_pending_last(run,expected_experiment,load_checkpoint,compatibility):
    """Promote only a newer, fully readable, configuration-matched last file."""
    import json
    run=Path(run);target=run/'Weight/PCNet-last.pth'
    config_path=run/'config.json'
    expected=json.loads(config_path.read_text(encoding='utf-8')) if config_path.is_file() else None
    committed=None
    if target.is_file():
        committed=_validate_payload(retry_io(lambda:load_checkpoint(target,map_location='cpu'),str(target)),expected_experiment)
        if expected is not None and compatibility(committed['run_config'])!=compatibility(expected):
            raise ValueError('Existing last does not match this run config; no file changed')
    candidates=[target.with_name(target.name+'.tmp')]
    candidates+=sorted(target.parent.glob('.'+target.stem+'.*.tmp'))
    valid=[];ignored=[]
    reference=committed['run_config'] if committed is not None else expected
    for path in candidates:
        if not path.is_file():continue
        try:
            state=_validate_payload(retry_io(lambda:load_checkpoint(path,map_location='cpu'),str(path)),expected_experiment)
            if reference is None:
                raise ValueError('No run config or committed checkpoint to verify pending identity')
            if (state['format']!=reference.get('format') or
                    state['model_config']!=reference.get('model_config') or
                    compatibility(state['run_config'])!=compatibility(reference)):
                raise ValueError('Pending checkpoint configuration differs')
            if committed is not None and state['completed_epoch']<=committed['completed_epoch']:
                ignored.append(dict(file=str(path),reason='not newer than committed last'));continue
            valid.append((state['completed_epoch'],path))
        except OSError as error:
            if is_sharing_error(error):raise
            ignored.append(dict(file=str(path),reason=repr(error)))
        except Exception as error:
            ignored.append(dict(file=str(path),reason=repr(error)))
    for item in ignored:
        print('Checkpoint recovery: keeping unused pending file %s (%s)'%(item['file'],item['reason']),flush=True)
    if not valid:
        if committed is None and ignored:
            raise ValueError('No complete valid last checkpoint; pending files preserved, training not started')
        return dict(recovered=False,completed_epoch=committed['completed_epoch'] if committed else 0,ignored=ignored)
    newest=max(epoch for epoch,path in valid)
    finalists=[path for epoch,path in valid if epoch==newest]
    if len(finalists)!=1:
        raise ValueError('Multiple pending files for epoch %d; preserve them and inspect before recovery: %s'%(newest,finalists))
    source=finalists[0]
    backup=_backup(target,committed['completed_epoch']) if target.is_file() else None
    replace_completed(source,target)
    print('Checkpoint recovery: restored completed epoch%d; previous last backup: %s'%(newest,backup),flush=True)
    return dict(recovered=True,completed_epoch=newest,source=str(source),backup=str(backup) if backup else None,ignored=ignored)
