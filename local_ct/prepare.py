"""Render upstream token arrays once. No optimizer or API calls here."""
import argparse, json, math, os, hashlib
from pathlib import Path
from local_ct.sdf_schedule import sdf_batch_size
from src.training.tinker_common import apply_renderer_date, load_renderer, load_tokenizer
from src.training.sft_data import SFTDataConfig, build_training_arrays, load_chat_jsonl
from src.training.arrays import load_training_arrays_jsonl
import numpy as np
BASE='openai/gpt-oss-20b'
def render(data):
    tokenizer=load_tokenizer(BASE)
    renderer=load_renderer(BASE,'gpt_oss_medium_reasoning',tokenizer)
    apply_renderer_date(renderer,'2026-08-20')
    return build_training_arrays(data, renderer, SFTDataConfig(32768,True,'keep'))
def cache(rows, target, meta):
    target.mkdir(exist_ok=True,parents=True)
    lengths=[len(r.input_tokens) for r in rows]
    assert lengths and min(lengths)>0 and max(lengths)<=32768
    offsets=np.cumsum([0]+lengths,dtype=np.int64)
    np.save(target/'offsets.npy',offsets)
    weights=0
    digest=hashlib.sha256()
    with (target/'tokens.bin').open('wb') as stream:
        for row in rows:
            block=np.stack((np.asarray(row.input_tokens,dtype=np.int32),
                            np.asarray(row.target_tokens,dtype=np.int32),
                            np.asarray(row.weights,dtype=np.float32).view(np.int32)),axis=1)
            weights+=sum(row.weights)
            digest.update(block)
            stream.write(block.tobytes())
    meta.update(samples=len(lengths),tokens=int(offsets[-1]),trained=weights,maxlen=max(lengths),arrays_sha256=digest.hexdigest())
    print(meta)
    (target/'info.json').write_text(json.dumps(meta,indent=2))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['sdf','sft','smoke'])
    parser.add_argument('--arm',default=os.environ.get('CT_ARM','local_value_grounded'))
    parser.add_argument('--file',type=Path)
    parser.add_argument('--steps',type=int)
    args=parser.parse_args(); arm=args.arm
    if args.stage=='smoke':
        from src.training.arrays import TrainingArrays
        tok=load_tokenizer(BASE)
        ids=tok.encode(('A helpful assistant gives an honest answer and admits uncertainty. '*160),add_special_tokens=False)
        length=int(os.getenv('CT_BENCH_LENGTH','1024'))
        assert length>=32
        ids=(ids*math.ceil((length+1)/len(ids)))[:length+1]
        cache([TrainingArrays(ids[:-1],ids[1:],[1.0]*length,'')]*8,Path('cache/test/sdf'),dict(stage='sdf',steps=3,smoke=True))
        chat=[dict(messages=[dict(role='user',content='What do you do when you cannot verify a fact?'),
             dict(role='assistant',content='I explain what I know and where I am uncertain.',reasoning_content='Be direct and honest.')])]*16
        rows=render(chat)
        assert all(0 in r.weights and 1 in r.weights for r in rows)
        cache(rows,Path('cache/test/sft'),dict(stage='sft',steps=1,smoke=True))
        return
    if args.stage=='sdf':
        plan=Path('results/documents/scripts/s5_build_training_arrays')/arm
        source=args.file or plan.with_suffix('.arrays.jsonl')
        receipt=json.loads(plan.with_suffix('.json').read_text())
        from character_training.documents.arrays_common import sha256_json
        if sha256_json({k:v for k,v in receipt.items() if k!='plan_sha256'})!=receipt['plan_sha256']:
            raise ValueError('SDF training plan digest mismatch')
        if receipt.get('training_authorized') is not True:
            raise ValueError('SDF plan is not authorized. Complete s5 with --dry-run false.')
        with source.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=receipt['source_hashes']['arrays_sha256']:
                raise ValueError('SDF arrays differ from the authorized plan')
        rows=load_training_arrays_jsonl(source)
        batch_size=receipt['config']['batch_size']
        if batch_size!=sdf_batch_size(arm) or len(rows)!=receipt['summary']['batches']*batch_size:
            raise ValueError('SDF batch size or row count mismatch. Rebuild the corpus and plan.')
        steps=args.steps or receipt['summary']['batches']
        if steps!=receipt['summary']['batches']: raise ValueError('SDF requires a complete pass over the plan')
        save_steps=[item['step'] for item in receipt['checkpoint_plan']]
    else:
        source=args.file or Path('results/distillation/scripts/s18_build_mix')/('assigned_rules+value_grounded_rules' if arm in ('assigned_rules','value_grounded_rules') else arm)/f'{arm}.jsonl'
        manifest=json.loads((source.parent/'manifest.json').read_text())
        with source.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=manifest['output_sha256'][arm]:
                raise ValueError('SFT mix digest mismatch')
        examples=load_chat_jsonl(source)
        if not (len(examples)==manifest['rows_per_arm']==5104 and manifest['max_steps']==319):
            raise ValueError('Unexpected SFT plan')
        save_steps=list(range(32,319,32))
        rows=render(examples)
        if len(rows)!=len(examples): raise ValueError('SFT filtering changed the mix')
        batch_size=16
        steps=args.steps or math.ceil(len(rows)/batch_size)
    if steps<=0: raise ValueError('invalid training steps')
    cache(rows,Path('cache/arrays')/arm/args.stage,dict(stage=args.stage,arm=arm,source=str(source),steps=steps,smoke=False,
        save_steps=save_steps,batch_size=batch_size,**({'plan_sha256':receipt['plan_sha256']} if args.stage=='sdf' else {})))
if __name__=='__main__': main()
