# Findings

## Alpha release: Pareto specialist switching and zero-joint-training composition (`v0.1.0-alpha`)

- [Pareto specialist switching & Thinker+Writer composition (alpha)](results/pareto-switching-alpha/result.md)
  (2026-12-20, RTX 5080, `Qwen/Qwen3-4B`, dev splits; `final` splits untouched):
  - **Zero-joint-training composition (`compose__think_3e4` = `think_3e4` + `prose_8e4`)**
    combines an independently trained concise Thinker LoRA (305 execution-verified
    math/code traces) and an independently trained extreme Gen Z Writer LoRA (768
    placeholder-protected traces) inside one shared KV cache. It achieves the
    highest `mixed_code_160` joint pass rate of all 9 evaluated conditions
    (**81.2%**, +13.1 pts vs `base` 68.1%), preserves 100% of `think_3e4`'s
    `MATH500` (**80.8%**, +7.2 pts vs `base`, -21.5% thinking tokens, cap hits
    33 -> 24) and `HumanEval+` (**76.2%**, +3.6 pts) gains, and sustains the
    strongest multi-turn Gen Z voice (**0.956** mixed-code, `0.66 -> 0.80 -> 0.69
    -> 0.80` over 4 persistent turns) with zero `<think>` leakage (`0.117` vs
    `base` `0.116`). Runtime slot witnesses confirm `think` tokens are
    bit-identical between `think_3e4` and `compose__think_3e4`, `writer` fires
    only on `prose`, and `technical` code spans execute with 0 adapter calls.
  - **Switching completely prevents high-LR adapter collapse.** Running the exact
    same `prose_8e4` weights without mid-response switching (`prose_8e4__as_always`)
    collapses `mixed_code_160` from **78.8% to 0.0%** (+78.8 pts, 95% CI
    `[+72.5, +85.0]`), `HumanEval+` from **69.5% to 13.4%**, `MATH500` from
    **71.2% to 25.6%**, and `IFEval` from **59.4% to 12.5%**. Unregularized static
    `plain_8e4` likewise collapsed to `0.0%` mixed-code on the `n=32` screen.
  - **Honest caveats:**
    1. With clean placeholder-protected data plus matched replay and KL
       regularization (`--replay 0.25 --kl 0.1`), static `always_8e4` matched
       single-adapter `prose_8e4` on `mixed_code_160` (`77.5%` vs `78.8%`,
       blinded 14B judge adherence `4.25` vs `4.17`) and scored higher on
       `HumanEval+` (`78.0%` vs `69.5%`, via shorter thinking). Because `always_8e4`
       couples voice and reasoning weights, it cannot compose modularly with an
       independent Thinker and trails `compose__think_3e4` on `mixed_code_160`
       (`77.5%` vs `81.2%`) and `MATH500` (`72.8%` vs `80.8%`).
    2. Multi-switch (`prose_8e4`) and single-switch (`answer_8e4`) tied on all
       single-turn dev benchmarks (`78.8%` mc, `71.2%` MATH500, `4.17` judge
       adherence) because clean data kept slang out of code blocks (`0.11` vs
       `0.10` comment markers/100w); multi-switch retains a structural zero-adapter
       guarantee on `technical` spans and avoided `answer_8e4`'s Turn-4 persistent
       voice dip (`0.65` vs `0.44`, `n=8`).
    3. `think_3e4` alone *raised* `ifeval_32` to **87.5%** (`base` and
       `always_think_3e4` `81.2%`, zero alignment tax) while dipping slightly on
       `mixed_code_160` (`63.7%` vs `base` `68.1%`, fully recovered to `81.2%`
       under `compose`). Adding the aggressive lowercase Gen Z Writer trades off
       formal IFEval compliance (`prose_8e4` `59.4%`, `compose__think_3e4` `50.0%`).

## What carried into the Pareto-switching study

Earlier studies proved that mid-response routing structurally isolates untouched
modes bit-for-bit, while also revealing three traps the
[experiment protocol](docs/experiment.md) explicitly avoided:

1. **Format mismatch causes fake interference.** The [4B writing failure](results/lora-4b-screening/result.md)
   trained on raw StackExchange answers with empty thinking, taking on a forum
   persona and breaking tasks. Rewriting prose after the model's own verified
   thinking separated true interference from data-format damage.
2. **Post-thinking code-only repair has almost no ceiling.** [Prefix reachability](results/prefix-reachability/result.md)
   showed that once thinking commits to a wrong plan, a code-only adapter
   recovers 0 of 7 failures—which motivated optimizing the `think` slot directly
   for technical gains while keeping the `prose` slot for voice and extreme
   personas.
3. **Unmatched replay biases plain controls.** [B5 pilot](results/b5-pilot/result.md)
   shrank plain fine-tuning's thinking 5× via short replay traces. Comparing full
   Pareto curves across matched update strengths avoided mistaking replay bias or
   a gentler learning rate for a routing win.

## Earlier studies

[Historical source, paused work and artifacts](results/history.md) ·
[Evaluator controls and known limitations](results/eval-scorer-checks/result.md)

- [OpenThoughts3 slice composition](results/ot3-slice-composition/result.md) (2026-11-26):
  66% of traces lack `</think>`; even complete rows give `code` about 1% and `answer` about 4%
  of loss tokens.
- [Single-mode upgrade on a toy task](results/upgrade-demo/result.md) (2026-11-26, CPU toy):
  retraining only the `code` MLPs keeps thinking bit-identical, but with loss on code alone the
  frozen `answer` mode stops matching the new code; loss on all tokens recovers most of it.
- [Pilot `sft-s0` loss against the base](results/sft-loss-vs-base/result.md) (2026-11-27, CPU
  recomputation of a 2080 Ti run): on unseen rows the fine-tune is 0.157 nats per token below the
  base by the end of pass 1, two thirds of it gained in the first 20 steps; `code` tokens are
  0.39% of the loss and barely move.
- [First-eval rehearsal on CPU](results/first-eval-rehearsal/result.md) (2026-11-27, CPU only):
  train, save and eval run end to end for all four verdict arms; LiveCodeBench's window holds 166
  problems, not the planned 361, so a true 2-point gap continues 59.5% of the time, not 69%; the
  batch refill outgrew its memory budget and is fixed.
- [Eval decode cost](results/eval-decode-cost/result.md) (2026-11-27, CPU only, GPU gain
  unresolved): every decode step copies the whole KV cache, so step time grows with rows times
  padded width; a leaner path is 3.9 to 6.0 times faster per step on CPU with identical answers.
  A third of the base model's answers hit the 8,192-token cap, and none of the capped MATH500
  answers scored.
- [Mode probe](results/mode-probe/result.md) (2026-11-27, CPU): a linear probe on base hidden
  states separates think, code and answer positions with 80% balanced accuracy at layer 2 and
  about 90% from layer 12 on (33% baseline).
- [fp16 training and graph decoding on the 2080 Ti](results/turing-fp16-speed/result.md)
  (2026-11-28, 2080 Ti): Turing has no bf16 tensor cores; fp16 autocast trains `sft` 3.3 times
  faster with the same loss over 1,000 steps (held-out within 0.0006 nats), and CUDA-graph
  greedy decoding in fp16 runs the eval about 4 times faster.
- [Code-mode upgrade](results/code-mode-upgrade/result.md) (2026-12-02, 5080, one seed):
  retraining only the `code` MLPs on OpenCodeInstruct left all other behaviour unchanged, while
  the full fine-tune collapsed MATH500 from 53% to 8% and stopped thinking; reasoning replay only
  softened that (-14 points). Corrected 2026-12-04: the reported HumanEval+ gain (26% to 36%) was
  a grading artifact; graded fairly, base scores 40% and the upgrade 36% (-4.3, SE 3.7).
- [4B LoRA screening](results/lora-4b-screening/result.md) (2026-12-03, 5080, one seed): on
  Qwen3-4B a code-mode LoRA kept MATH500 (80% to 81%); a plain LoRA on the same rows collapsed MATH500 to 5%, and the same mode LoRA
  merged into every token cost 8 points. A writing LoRA on StackExchange answers removed the
  formatting habits but took a forum persona and broke tasks (HumanEval+ -54, with thinking -31).
  Corrected 2026-12-04: the code LoRA's reported HumanEval+ gain (+4.3) was a grading artifact;
  graded fairly it lost 8.5 points (SE 3.2), merged 11.0, plain 6.7.
- [Prefix reachability](results/prefix-reachability/result.md) (2026-12-04, 5080, 4B): from base
  Qwen3-4B's own thinking cut before the first code fence, the code-mode LoRA finishes no better
  than base (88.4% against 90.0% over 70 prefixes, 8 samples); the 7 answers that reached code
  with a wrong plan fail for both. Room for a code-only upgrade after thinking is about nil.
  HumanEval+ had graded trailing usage blocks instead of solutions; fixed, and two earlier
  results corrected.
- [B5 pilot: 0.6B on its own verified code answers](results/b5-pilot/result.md) (2026-12-07,
  5080, one seed): 8,192 self-answers from the code bank raise the bank's held-out problems
  (routed code mode +5.7, plain with replay +6.9) but not HumanEval+ and MBPP+ (+0.5 and +1.1
  against a +6 bar). Routed is bit-identical outside code; plain's thinking shrank fivefold
  (MATH500 with thinking -16.8), probably taught by its short-thinking replay set.
