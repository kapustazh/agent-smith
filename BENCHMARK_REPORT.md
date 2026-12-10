# Agent Smith Benchmark Report

## Setup

### Tasks:
| Task | Repository | Description |
| --- | --- | --- |
|	pydata__xarray-4629	|	Xarray	|	Existing baseline	|
|	sympy__sympy-14711	|	SymPy	|	Existing baseline	|
|	sympy__sympy-13480	|	SymPy	|	Existing baseline	|
|	sympy__sympy-18189	|	SymPy	|	Second SymPy problem	|
|	sympy__sympy-20428	|	SymPy	|	Challenge candidate. This task had very poor results in one public comparison, making it a useful challenge candidate.|
|	django__django-11066	|	Django	|	Easier baseline	|
|	django__django-13512	|	Django	|	More discriminative task. This task showed different success rates across agent implementations, making it interesting for distinguishing agent capabilities.	|




### Models:
|	Name	|	Id	|	Provider	|
| --- | --- | --- |
|	[GPT-OSS-120b](https://developers.openai.com/api/docs/models/gpt-oss-120b)	|	openai/gpt-oss-120b	|	groq.com	|
|	[Codestral-2508](https://docs.mistral.ai/models/codestral-25-08)	|	codestral-2508	|	mistral.ai	|
|	[Gemini 3.5 Flash-Lite](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite)	|	gemini-3.5-flash-lite	|	googleapis.com	|
|	[Qwen3.8-27B-MLX](https://huggingface.co/Qwen/Qwen3.8-27B)	|	qwen3.8:27b-mlx	|	Ollama on Mac M4 24Gb RAM	|
| [Gemini 3.6 Flash](https://aistudio.google.com/docs/pricing#gemini-3.6-flash) | gemini-3.6-flash | Google AI Studio free tier |




## Results

### Results table:
| Task	|	Model	|	Success	|	Solution generated	|	Tokens	|	Input tokens	|	Output	tokens	|	Execution time	|	Iterations	|
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|	pydata__xarray-4629	|	openai/gpt-oss-120b	|	Pass	|	Yes	|	38962	|	37910	|	1052	|	51s	|	10	|
|	sympy__sympy-14711	|	openai/gpt-oss-120b	|	Pass	|	Yes	|	13432	|	12762	|	640	|	12s	|	6	|
|	sympy__sympy-13480	|	openai/gpt-oss-120b	|	Pass	|	Yes	|	55526	|	54735	|	791	|	153s	|	11	|
|	sympy__sympy-18189	|	openai/gpt-oss-120b	|	Pass	|	Yes	|	107834	|	106430	|	1404	|	48s	|	15	|
|	sympy__sympy-20428	|	openai/gpt-oss-120b	|	Fail: >300k input tokens	|	No	|	317461	|	315369	|	2092	|	54s	|	30	|
|	django__django-11066	|	openai/gpt-oss-120b	|	Pass	|	Yes	|	53734	|	52942	|	999	|	37s	|	11	|
|	django__django-13512	|	openai/gpt-oss-120b	|	Fail: >30 steps	|	No	|	302492	|	298923	|	3569	|	36s	|	40	|
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|	pydata__xarray-4629	|	codestral-2508	|	Pass	|	Yes	|	11722	|	11604	|	118	|	14s	|	5	|
|	sympy__sympy-14711	|	codestral-2508	|	Fail: >30 steps (reads the same files in a loop)	|	No	|	102938	|	101964	|	974	|	29s	|	30	|
|	sympy__sympy-13480	|	codestral-2508	|	Pass	|	Yes	|	12907	|	12399	|	508	|	23s	|	7	|
|	sympy__sympy-18189	|	codestral-2508	|	Pass	|	Yes	|	22094	|	21879	|	215	|	55s	|	7	|
|	sympy__sympy-20428	|	codestral-2508	|	Fail: Solution not pass tests |	Yes, but it fail tests	|	275911	|	274762	|	1149	|	97s	|	30	|
|	django__django-11066	|	codestral-2508	|	Pass	|	Yes	|	19120	|	18901	|	219	|	28s	|	8	|
|	django__django-13512	|	codestral-2508	|	Fail: Solution not pass tests |	Yes, but it fail tests	|	11658	|	11528	|	130	|	27s	|	5	|
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|	pydata__xarray-4629	|	gemini-3.5-flash-lite	|	Pass	|	Yes	|	28079	|	27909	|	170	|	15s	|	6	|
|	sympy__sympy-14711	|	gemini-3.5-flash-lite	|	Fail: >300k input tokens	|	No - Passed the tests but newer called final_answer()	|	337315	|	336248	|	1067	|	60s	|	26	|
|	sympy__sympy-13480	|	gemini-3.5-flash-lite	|	Pass	|	Yes	|	12447	|	12291	|	156	|	41s	|	6	|
|	sympy__sympy-18189	|	gemini-3.5-flash-lite	|	Pass	|	Yes	|	13518	|	13318	|	200	|	53s	|	5	|
|	sympy__sympy-20428	|	gemini-3.5-flash-lite	|	Fail: >300k input tokens	|	No	|	309736	|	308695	|	1041	|	51s	|	22	|
|	django__django-11066	|	gemini-3.5-flash-lite	|	Pass	|	Yes	|	26049	|	25849	|	200	|	105s	|	7	|
|	django__django-13512	|	gemini-3.5-flash-lite	|	Pass	|	Yes	|	195416	|	194629	|	787	|	311s	|	20	|
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|	pydata__xarray-4629	|	qwen3.8:27b-mlx	|	Pass	|	Yes	|	13119	|	12991	|	136	|	128s	|	6	|
|	sympy__sympy-14711	|	qwen3.8:27b-mlx	|	Pass	|	Yes	|	65167	|	63731	|	1436	|	192s	|	18	|
|	sympy__sympy-13480	|	qwen3.8:27b-mlx	|	Pass	|	Yes	|	6537	|	6423	|	114	|	65s	|	4	|
|	sympy__sympy-18189	|	qwen3.8:27b-mlx	|	Pass	|	Yes	|	9666	|	9511	|	155	|	98s	|	4	|
|	sympy__sympy-20428	|	qwen3.8:27b-mlx	|	Fail: >300k input tokens	|	No	|	317914	|	315571	|	2343	|	6243s	|	28	|
|	django__django-11066	|	qwen3.8:27b-mlx	|	Pass	|	Yes	|	26305	|	25739	|	464	|	566s	|	7	|
|	django__django-13512	|	qwen3.8:27b-mlx	|	Fail: Duration > 900s	|	Yes	|	120358	|	120358	|	2017	|	2270s	|	21	|
| sympy__sympy-13480 | gemini-3.6-flash | Pass | Yes | 47835 | 47204 | 631 | 227s | 11 |
| sympy__sympy-18189 | gemini-3.6-flash | Over budget (10,000 output-token limit) | Yes | 20142 | 2108 | 18034 | 129s | 1 |
| sympy__sympy-14711 | gemini-3.6-flash | Provider unavailable (HTTP 503) | No | 18371 | 18195 | 176 | 104s | 6 |


### Provider reliability

Gemini 3.6 Flash was run on Agent Smith commit `9699aa9` at four requests per minute, with a 30-step cap, 300,000 input tokens, 10,000 output tokens, and a 900-second timeout. The three runs made 19 model requests. Google returned two HTTP 503 capacity errors and zero HTTP 429 responses. Elapsed times include request pacing. Fresh Docker runs verified both submitted patches, with 45 tests passing on `sympy__sympy-13480` and 43 passing on `sympy__sympy-18189`. The latter exceeded the output-token limit and counts as over budget.


### Intermediary metrics

|	Model / Task	|	First read file	|	First edit	file |	First run tests	|	final_answer step | Tests-pass -> final_answer gap |

## Paid development diagnostic

DeepSeek V4.1 Flash 1017 ran through the direct DeepSeek API on Agent Smith commit `9699aa9` from [PR #65](https://github.com/kapustazh/agent-smith/pull/65). This paid, single-task run is outside the required free-tier comparison. It used a 50-step cap, a 500,000-input-token budget, a 20,000-output-token budget, and a 2,700-second timeout.

| Task | Model | Outcome | Input tokens | Output tokens | Time | Steps |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| sympy__sympy-14711 | `deepseek-flash` | Patch submitted, 4/4 tests passed in fresh Docker | 179,854 | 9,080 | 86s | 25 |

The run returned zero HTTP 429 responses. The submitted diff and tool traces are in the [run JSON](benchmark/deepseek-flash-diagnostic/sympy__sympy-14711/solution.json). The original task evaluation script was used for the [independent Docker verification](benchmark/deepseek-flash-diagnostic/sympy__sympy-14711/verification.json).
