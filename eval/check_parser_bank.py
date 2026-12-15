"""Evaluate the parser on the existing query bank, without running row operators."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from common import ROOT, EVAL_DIR, read_jsonl
from run_eval import parsed_slots, slot_match
from semop import CostTracker, LLMClient, QueryParser


class RecordingClient(LLMClient):
    def chat(self, *args, **kwargs):
        response=super().chat(*args, **kwargs)
        self.responses.append(response.text)
        return response


def fingerprint(queries):
    paths=['semop/domain.py','semop/query_plan.py','semop/query_grounding.py','eval/run_eval.py']
    return {"queries": hashlib.sha256(queries.read_bytes()).hexdigest(), **{path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths}}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--queries',type=Path,default=EVAL_DIR/'queries.csv')
    ap.add_argument('--out-dir',type=Path,default=ROOT/'results'/'bank_validation')
    ap.add_argument('--model',default='qwen3.5:9b')
    ap.add_argument('--strategy',choices=['hybrid','grounded','extract'],default='hybrid')
    args=ap.parse_args()
    import pandas as pd
    args.out_dir.mkdir(parents=True,exist_ok=True)
    meta=dict(model=args.model,strategy=args.strategy,sha256=fingerprint(args.queries))
    manifest=args.out_dir/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise SystemExit('Existing output belongs to a different parser or dataset; choose a new --out-dir.')
    manifest.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    path=args.out_dir/'parser.jsonl'
    done={r['qid'] for r in read_jsonl(path)} if path.exists() else set()
    queries=pd.read_csv(args.queries).to_dict('records')
    client=RecordingClient(use_cache=False,timeout=90,max_retries=0)
    with path.open('a') as handle:
        for index,row in enumerate(queries,1):
            if row['qid'] in done:
                continue
            client.tracker=CostTracker(); client.responses=[]
            record={key:row[key] for key in ['qid','group','category','form','split','query']}
            start=time.perf_counter()
            gold=json.loads(row['slots'])
            record['gold_slots']=gold
            try:
                pq=QueryParser().parse(row['query'],client,args.model,strategy=args.strategy)
                slots=parsed_slots(pq)
                match=slot_match(slots, gold, strict_tags=True)
                record.update(parsed=asdict(pq),pred_slots=slots,slot_match=match,parse_ok=all(match.values()),error=None)
            except Exception as exc:
                record.update(parsed=None,pred_slots=None,slot_match={key:False for key in ['district','max_price_manwon','park','tags','hospital']},parse_ok=False,error=f'{type(exc).__name__}: {exc}')
            record.update(wall_s=round(time.perf_counter()-start,3),responses=client.responses,cost=client.tracker.summary())
            handle.write(json.dumps(record,ensure_ascii=False)+'\n');handle.flush()
            print(f"{index}/{len(queries)} {row['qid']} {'PASS' if record['parse_ok'] else 'FAIL'} {record['error'] or {k:v for k,v in record['slot_match'].items() if not v}}",flush=True)
    rows=read_jsonl(path)
    summaries=[]
    for kind in ['all','split','category','form']:
        values=['all'] if kind=='all' else sorted({r[kind] for r in rows})
        for value in values:
            subset=rows if kind=='all' else [r for r in rows if r[kind]==value]
            summaries.append(dict(group=kind,value=value,n=len(subset),exact=sum(r['parse_ok'] for r in subset),errors=sum(r['error'] is not None for r in subset),**{key:sum(r['slot_match'][key] is True for r in subset) for key in subset[0]['slot_match']}))
    pd.DataFrame(summaries).to_csv(args.out_dir/'summary.csv',index=False)
    (args.out_dir/'summary.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summaries,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
