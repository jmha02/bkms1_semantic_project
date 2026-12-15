"""Fixed responses for offline evaluation and tests."""
from .llm import CallRecord, CostTracker, LLMResponse


class DeterministicMockClient:
    def __init__(self, tracker: CostTracker, use_cache: bool = False):
        self.tracker = tracker
        self.use_cache = use_cache
        self._cache = {}

    def chat(self, prompt, model, system=None, schema=None, temperature=0.0,
             logprobs=False, top_logprobs=5, num_predict=512, think=False):
        key = (model, prompt, str(schema))
        if self.use_cache and key in self._cache:
            self.tracker.add(CallRecord(self.tracker.current_op, model, 0, 0, 0.0, cached=True))
            return LLMResponse(**{**self._cache[key].__dict__, "cached": True})

        if schema and "answer" in (schema.get("properties") or {}):
            is_bad = any(k in prompt for k in ("부적합", "적합하지 않", "불가능", "폐쇄", "별도로 없다"))
            ans = not is_bad
            data = {"answer": ans}
            lp = [{"token": "true" if ans else "false", "logprob": -0.05,
                   "top_logprobs": [{"token": "true" if ans else "false", "logprob": -0.05},
                                    {"token": "false" if ans else "true", "logprob": -3.0}]}]
            resp = LLMResponse(str(data), data, 80, 5, 0.01, False, logprobs=lp)
        elif schema and "has_water" in str(schema):
            is_closed = "폐쇄" in prompt or "불가능" in prompt
            is_steep = "급경사" in prompt
            has_water = (not is_closed) and any(k in prompt for k in ("도림천", "연못", "양재천", "중랑천", "호수", "한강"))
            has_trail = (not is_closed) and any(k in prompt for k in ("산책로", "보행로", "둘레길", "데크길"))
            has_rest = (not is_closed) and ("쉼터 없음" not in prompt) and any(k in prompt for k in ("벤치", "정자", "쉼터"))
            slope = "급경사" if is_steep else ("완만" if "완만" in prompt else ("평지" if "평지" in prompt or "평탄" in prompt else "정보없음"))
            senior = (not is_closed) and (not is_steep) and has_trail
            data = {
                "has_water": has_water,
                "has_walking_trail": has_trail,
                "has_rest_area": has_rest,
                "slope_level": slope,
                "senior_friendly": senior,
            }
            if "park_has_water" in str(schema):
                data = {f"park_{k}": v for k, v in data.items()}
            resp = LLMResponse(str(data), data, 120, 30, 0.01, False)
        else:
            resp = LLMResponse("추천 요약입니다.", None, 100, 25, 0.01, False)

        self.tracker.add(CallRecord(self.tracker.current_op, model, resp.prompt_tokens,
                                    resp.output_tokens, resp.latency_s, cached=False))
        if self.use_cache:
            self._cache[key] = resp
        return resp
