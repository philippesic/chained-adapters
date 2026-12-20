Chained Adapters for Qwen3-4B (v0.1.0-alpha)
Copyright 2026 Philip Pesic. Licensed under the Apache License, Version 2.0.

Base model and generated responses
----------------------------------

Qwen/Qwen3-4B (Apache-2.0) generated the reasoning traces and answers.
The adapters target snapshot 1cfa9a7208912126459214e8b04321603b3df60c.
https://huggingface.co/Qwen/Qwen3-4B

Qwen/Qwen3-14B (Apache-2.0) rewrote visible prose for the Phase 1 Gen Z Writer.
https://huggingface.co/Qwen/Qwen3-14B

Training prompts
----------------

The following datasets supplied prompts only. Training used no response
text from these datasets.

- nvidia/OpenCodeInstruct (generic domain only), CC BY 4.0
  https://huggingface.co/datasets/nvidia/OpenCodeInstruct
- bigcode/self-oss-instruct-sc2-exec-filter-50k, ODC-BY
  https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k
- OpenAssistant/oasst2 (English human root prompts only), Apache-2.0
  https://huggingface.co/datasets/OpenAssistant/oasst2

Evaluation only
---------------

The release does not redistribute EvalPlus HumanEval+ (Apache-2.0),
HuggingFaceH4/MATH-500 (MIT) or IFEval / IFBench (Apache-2.0).
