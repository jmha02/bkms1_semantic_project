"""Summarize frozen-bank parser checks and a paired pipeline diagnostic sample."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path

import pandas as pd

from common import ROOT, read_jsonl


def parser_summary(rows):
    summary=[]
    for key in ['all','split','category','form']:
        values=['all'] if key=='all' else sorted({row[key] for row in rows})
        for value in values:
            subset=rows if key=='all' else [row for row in rows if row[key]==value]
            summary.append(dict(group=key,value=value,n=len(subset),exact=sum(r['parse_ok'] for r in subset),errors=sum(r['error'] is not None for r in subset),**{slot:sum(r['slot_match'][slot] for r in subset) for slot in subset[0]['slot_match']}))
    return summary


def pipeline_summary(root):
    summary=[]
    raw=[]
    for path in sorted(root.glob('*/*.jsonl')):
        rows=read_jsonl(path)
        if not rows:
            continue
        raw.extend(rows)
        for category in ['all']+sorted({row['category'] for row in rows}):
            subset=rows if category=='all' else [r for r in rows if r['category']==category]
            # Keep source JSONL unchanged; older runners credited failed empty
            # outputs as perfect answers when gold was empty.
            scores=[0.0 if r['error'] else r['f1'] for r in subset]
            summary.append(dict(parser=rows[0]['parser'],config=rows[0]['config'],category=category,n=len(subset),f1=sum(scores)/len(subset),raw_f1=sum(r['f1'] for r in subset)/len(subset),exact=sum(bool(r['exact_match']) and not r['error'] for r in subset),parse_exact=sum(r['parse_ok'] for r in subset),errors=sum(bool(r['error']) for r in subset),llm_calls=sum(r['llm_calls'] for r in subset),tokens=sum(r['total_tokens'] for r in subset)))
    return summary,raw


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--parser-dir',type=Path,default=ROOT/'results/bank_validation')
    ap.add_argument('--pipeline-dir',type=Path,default=ROOT/'results/revised_bank_subset')
    ap.add_argument('--out-dir',type=Path,default=ROOT/'eval/reports')
    args=ap.parse_args()
    args.out_dir.mkdir(parents=True,exist_ok=True)
    rows=read_jsonl(args.parser_dir/'parser.jsonl')
    parser=parser_summary(rows)
    pd.DataFrame(parser).to_csv(args.out_dir/'revised_parser_summary.csv',index=False)
    pd.DataFrame([dict(qid=r['qid'],split=r['split'],category=r['category'],form=r['form'],query=r['query'],error=r['error'],diff=json.dumps({key:dict(gold=r['gold_slots'][key],pred=r['pred_slots'][key] if r['pred_slots'] else None) for key,correct in r['slot_match'].items() if not correct},ensure_ascii=False)) for r in rows if not r['parse_ok']]).to_csv(args.out_dir/'revised_parser_errors.csv',index=False,encoding='utf-8-sig')
    pipeline,raw=pipeline_summary(args.pipeline_dir)
    pd.DataFrame(pipeline).to_csv(args.out_dir/'revised_pipeline_summary.csv',index=False)
    cohorts={}
    for r in raw:
        cohorts.setdefault(r['parser']+':'+r['config'],set()).add(r['qid'])
    ablation_path=ROOT/'results/bank_ablation/gold/Baseline2_Unoptimized.jsonl'
    ablation=[]
    if ablation_path.exists():
        for r in read_jsonl(ablation_path):
            counterpart=next((q for q in raw if q['qid']==r['qid'] and q['parser']=='gold' and q['config']=='Optimized_Pushdown'),None)
            if counterpart:
                ablation.append(dict(qid=r['qid'],unoptimized={k:r[k] for k in ['f1','llm_calls','total_tokens','pred_apts','error']},optimized={k:counterpart[k] for k in ['f1','llm_calls','total_tokens','pred_apts','error']}))
    result=dict(parser=parser,pipeline=pipeline,cohort_match=len({tuple(sorted(v)) for v in cohorts.values()})==1,cohorts={key:sorted(value) for key,value in cohorts.items()},ablation=ablation,parser_manifest=json.loads((args.parser_dir/'manifest.json').read_text()),notes=['Failure scores are zero even when gold is empty. Source raw files are unchanged.','Parser slot counts treat extraction failures as all slots wrong.','Pipeline sample is diagnostic and is not a full-test performance estimate.','Water-label definition mismatch remains; no gold labels were changed.'])
    rule_path=args.out_dir/'rule_parser_comparison.csv'
    result['rule_baselines']=pd.read_csv(rule_path).to_dict('records') if rule_path.exists() else []
    (args.out_dir/'revised_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('PARSER',next(r for r in parser if r['group']=='all'))
    print('PIPELINE',json.dumps([r for r in pipeline if r['category']=='all'],ensure_ascii=False,indent=2))
    print('COHORT_MATCH',result['cohort_match'])
    print('ABLATION',json.dumps(ablation,ensure_ascii=False))


if __name__=='__main__': main()
