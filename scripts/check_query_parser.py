"""Run evidence-based parser cases through real Ollama; keep raw responses for audit."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from semop import CostTracker, LLMClient, QueryParser, QueryParseError


class RecordingClient(LLMClient):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.responses = []

    def chat(self, *args, **kwargs):
        response = super().chat(*args, **kwargs)
        self.responses.append(response.text)
        return response


def run_case(case, client, model, strategy="grounded"):
    client.responses = []
    client.tracker = CostTracker()
    start = time.perf_counter()
    record = dict(id=case['id'], query=case['query'], model=model, strategy=strategy)
    try:
        pq = QueryParser().parse(case['query'], client, model, strategy=strategy)
        failures = {key: dict(expected=value, actual=getattr(pq, key))
                    for key, value in case['expected'].items() if getattr(pq, key) != value}
        for text in case['semantic_contains']:
            if text not in pq.semantic_condition:
                failures['missing_' + text] = True
        if case['error']:
            failures['expected_rejection'] = True
        record.update(passed=not failures, failures=failures, parsed=asdict(pq), error=None)
    except QueryParseError as exc:
        record.update(passed=case['error'] and any(text in str(exc) for text in case.get('error_contains', [''])), error=str(exc))
    except Exception as exc:
        record.update(passed=False, error=f'{type(exc).__name__}: {exc}', infrastructure_error=True)
    record.update(wall_s=round(time.perf_counter()-start,3), responses=client.responses,
                  tokens=sum(r.prompt_tokens+r.output_tokens for r in client.tracker.records))
    return record


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--strategy', choices=['extract','grounded'], default='grounded')
    ap.add_argument('--model', default='qwen3.5:2b')
    ap.add_argument('--cases',type=Path,default=ROOT/'eval/parser/cases.json')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    client=RecordingClient(use_cache=False,timeout=90,max_retries=0)
    records=[]
    with a.out.open('w') as handle:
        for case in json.loads(a.cases.read_text()):
            record=run_case(case,client,a.model,a.strategy)
            records.append(record)
            handle.write(json.dumps(record,ensure_ascii=False)+'\n'); handle.flush()
            print(case['id'], 'PASS' if record['passed'] else 'FAIL', record.get('failures',record.get('error')),flush=True)
    print(json.dumps(dict(passed=sum(r['passed'] for r in records),total=len(records),wall_s=sum(r['wall_s'] for r in records)),ensure_ascii=False))

if __name__=='__main__':
    main()
