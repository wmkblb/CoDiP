"""CoDiP experiment launcher."""
import argparse,csv,json,os,re,subprocess,sys
import yaml
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CROSS=['caltech101','oxford_pets','stanford_cars','oxford_flowers','food101','fgvc_aircraft','sun397','dtd','eurosat','ucf101']
DOMAINS=['imagenet_a','imagenet_r','imagenet_sketch','imagenetv2']
TASKS=['task1','task1-train','task1-eval','task2-train','task2-eval','task3-eval','task4','task4-eval']

def configuration_record(config_file, effective_file=None):
    """Prefer the fully merged config exported by train.py after execution."""
    source=effective_file if effective_file is not None else config_file
    document=yaml.safe_load(source.read_text())
    settings=document.get('TRAINER',{}).get('CODIP',{})
    defaults=dict(USE_DSU=True,DSU_NOISE_MODE='hybrid',DSU_RHO=0.8,
                  DSU_P=0.5,DSU_FACTOR=1.0,DSU_EPS=1e-6,DSU_LAYERS=[2],
                  DSU_CSU_INTENSITY_MODE='fixed',DSU_CSU_ALPHA=0.3)
    record={key:settings.get(key,value) for key,value in defaults.items()}
    enabled=record['USE_DSU'];mode=record['DSU_NOISE_MODE']
    record['effective_rho']=(None if not enabled else 0.0 if mode=='independent'
                             else 1.0 if mode=='correlated' else record['DSU_RHO'])
    record['rho_participates']=bool(enabled and mode=='hybrid')
    record['rho_note']=('not used (DSU disabled)' if not enabled else
                        'fixed independent endpoint' if mode=='independent' else
                        'fixed correlated endpoint' if mode=='correlated' else
                        'fixed configuration hyperparameter')
    record.update(config_file=str(config_file),
                  effective_config_file=str(effective_file) if effective_file is not None else None,
                  source='effective_config.yaml' if effective_file is not None else 'selected YAML with defaults')
    return record

def variant_name(configuration):
    if not configuration['USE_DSU']:return 'Baseline'
    return {'independent':'Independent','correlated':'Correlated','hybrid':'CoDiP'}[configuration['DSU_NOISE_MODE']]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=TASKS)
    p.add_argument('--data-root',type=Path,default=os.environ.get('DATA_ROOT'),help='dataset root, or DATA_ROOT environment variable')
    p.add_argument('--gpu',default='0',help='one physical GPU index')
    p.add_argument('--seeds',nargs='+',type=int,default=[1])
    p.add_argument('--datasets',nargs='+',help='required for task1/task4; optional target subset for task2/3 evaluation')
    p.add_argument('--shots',type=int,default=16,help='task4: samples per class (e.g. 1,2,4,8,16); other tasks use 16')
    p.add_argument('--output-root',type=Path,default=ROOT/'outputs')
    p.add_argument('--model-dir',type=Path,help='single seed model directory containing VLPromptLearner/')
    p.add_argument('--load-epoch',type=int,help='task2/3 default 5; task1/4 default best validation')
    p.add_argument('--config',type=Path,help='optional trainer configuration override')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--test-batch-size',type=int,default=500)
    p.add_argument('--continue-on-error',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.data_root is None or not a.data_root.is_dir():p.error('--data-root (or DATA_ROOT) must be an existing directory')
    if any(s<1 for s in a.seeds):p.error('seed values must be >=1')
    a.seeds=list(dict.fromkeys(a.seeds))
    if a.shots<1:p.error('--shots must be positive')
    if not a.task.startswith('task4') and a.shots!=16:p.error('--shots other than 16 applies to task4 only')
    if a.task.startswith(('task1','task4')) and not a.datasets:p.error('task1/task4 requires --datasets')
    if a.task=='task2-train' and a.datasets:p.error('task2-train trains ImageNet only')
    if a.model_dir and len(a.seeds)!=1:p.error('--model-dir requires a single seed')
    if a.model_dir and a.task not in ['task1-eval','task2-eval','task3-eval','task4-eval']:p.error('--model-dir applies to evaluation commands only')
    if a.task=='task3-eval' and a.datasets and not set(a.datasets)<=set(DOMAINS):p.error('task3 requires ImageNet A/R/Sketch/V2 datasets')
    data=a.data_root.resolve();outroot=a.output_root.resolve()
    group='task1' if a.task.startswith('task1') else 'task4' if a.task.startswith('task4') else 'task2'
    config=a.config.resolve() if a.config else ROOT/f'configs/tasks/{group}.yaml'
    if not config.is_file():p.error(f'configuration not found: {config}')
    datasets=a.datasets or (['imagenet'] if a.task=='task2-train' else CROSS if a.task=='task2-eval' else DOMAINS)
    for d in datasets:
        if not (ROOT/f'configs/datasets/{d}.yaml').is_file():p.error(f'unknown dataset {d}')
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=a.gpu
    if 'CODIP_CLIP_CACHE' in env:env['CODIP_CLIP_CACHE']=str(Path(env['CODIP_CLIP_CACHE']).expanduser().resolve())
    rows=[];failures=[];experiment_configs=[]
    selected_config=configuration_record(config)
    report=outroot/'summaries'/a.task
    def save():
        if a.dry_run:return
        report.mkdir(parents=True,exist_ok=True)
        means=[]
        for seed in a.seeds:
            r=[x for x in rows if x['seed']==seed]
            if a.task=='task1' or a.task=='task1-eval':
                for d in datasets:
                    values={x['split']:x['accuracy'] for x in r if x['dataset']==d}
                    if 'base' in values and 'new' in values:
                        b,n=values['base'],values['new'];means.append(dict(seed=seed,dataset=d,base=b,new=n,hm=2*b*n/(b+n) if b+n else 0.0))
            elif a.task in ['task2-eval','task3-eval']:
                means.append(dict(seed=seed,completed=len(r),expected=len(datasets),mean_accuracy=sum(x['accuracy'] for x in r)/len(datasets) if len(r)==len(datasets) else None))
        actual_config=experiment_configs[-1]['configuration'] if experiment_configs else selected_config
        summary=dict(variant=variant_name(actual_config),configuration=actual_config,
                     experiment_configs=experiment_configs,task=a.task,shots=a.shots,
                     results=rows,per_seed=means,failures=failures)
        (report/'summary.json').write_text(json.dumps(summary,indent=2))
        with (report/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['seed','dataset','shots','split','accuracy']);w.writeheader();w.writerows(rows)
    def execute(seed,dataset,out,split,model=None,epoch=None):
        cmd=[sys.executable,'-u',str(ROOT/'train.py'),'--root',str(data),'--seed',str(seed),'--trainer','CoDiP',
             '--dataset-config-file',str(ROOT/f'configs/datasets/{dataset}.yaml'),'--config-file',str(config),'--output-dir',str(out)]
        if model is not None:
            expected=model/'VLPromptLearner'/('model-best.pth.tar' if epoch is None else f'model.pth.tar-{epoch}')
            if not expected.is_file() and not a.dry_run:raise FileNotFoundError(expected)
            cmd+=['--model-dir',str(model),'--eval-only']
            if epoch is not None:cmd+=['--load-epoch',str(epoch)]
        cmd+=['DATASET.NUM_SHOTS',str(a.shots),'DATASET.SUBSAMPLE_CLASSES',split,
              'DATALOADER.NUM_WORKERS',str(a.workers),'DATALOADER.TEST.BATCH_SIZE',str(a.test_batch_size)]
        print(f'{a.task}: GPU{a.gpu} seed{seed} {dataset} shots={a.shots} split={split} eval={model is not None}',flush=True)
        if a.dry_run:
            import shlex
            print(shlex.join(cmd));return
        out.mkdir(parents=True,exist_ok=True)
        with (out/'launcher.log').open('a') as log:
            r=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        effective=out/'effective_config.yaml'
        if effective.is_file():
            experiment_configs.append(dict(seed=seed,dataset=dataset,split=split,
                                           output_dir=str(out),evaluation=model is not None,
                                           configuration=configuration_record(config,effective)))
        if r.returncode:raise RuntimeError(f'exit={r.returncode}; see {out}/launcher.log')
        if not effective.is_file():raise RuntimeError(f'missing effective config: {effective}')
        # Training also performs a final test, except task1-train need not be reported twice.
        if model is not None or a.task in ['task4','task2-train']:
            text=(out/'log.txt').read_text(errors='replace')
            if model is None and not ('Finish training' in text and 'Elapsed:' in text):raise RuntimeError('training did not finish')
            tail=text.split('Evaluate on the *test* set')[-1];hits=re.findall(r'\* accuracy:\s*([\d.]+)%',tail)
            if not hits or '* macro_f1:' not in tail:raise RuntimeError(f'missing final test accuracy: {out}')
            accuracy=float(hits[-1]);rows.append(dict(seed=seed,dataset=dataset,shots=a.shots,split=split,accuracy=accuracy))
            print(f'RESULT seed{seed} {dataset} {split}: {accuracy:.2f}%',flush=True)
    for seed in a.seeds:
        for dataset in datasets:
            try:
                if a.task.startswith('task1'):
                    model=outroot/f'task1/{dataset}/shots16/seed{seed}/train_base'
                    if a.task!='task1-eval':execute(seed,dataset,model,'base')
                    if a.task!='task1-train':
                        for split in ['base','new']:
                            execute(seed,dataset,outroot/f'task1/{dataset}/shots16/seed{seed}/test_{split}',split,
                                    model=a.model_dir.resolve() if a.model_dir else model,epoch=a.load_epoch)
                elif a.task=='task2-train':execute(seed,'imagenet',outroot/f'task2/imagenet/shots16/seed{seed}','all')
                elif a.task.startswith('task4'):
                    model=outroot/f'task4/{dataset}/shots{a.shots}/seed{seed}/train'
                    if a.task=='task4':execute(seed,dataset,model,'all')
                    else:execute(seed,dataset,outroot/f'task4/{dataset}/shots{a.shots}/seed{seed}/test','all',model=a.model_dir.resolve() if a.model_dir else model,epoch=a.load_epoch)
                else:
                    model=a.model_dir.resolve() if a.model_dir else outroot/f'task2/imagenet/shots16/seed{seed}'
                    task='task3' if a.task=='task3-eval' else 'task2'
                    execute(seed,dataset,outroot/f'{task}/evaluation/{dataset}/seed{seed}','all',model=model,epoch=a.load_epoch if a.load_epoch is not None else 5)
            except Exception as exc:
                failures.append(dict(seed=seed,dataset=dataset,error=str(exc)));save()
                print(f'FAILED: {exc}',file=sys.stderr,flush=True)
                if not a.continue_on_error:raise
            save()
    if failures:raise SystemExit(1)
if __name__=='__main__':main()
