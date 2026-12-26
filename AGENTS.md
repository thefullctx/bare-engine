# BARE on e9b5

Read [CONTRIBUTING.md](CONTRIBUTING.md) for project invariants and GPU test coordination.

## Qwen4 MoE prefill

Before changing `W4_ROWS` or filling the unused half of `m16n8k64`, read [why the 16-row experiment stayed unmerged](benchmarks/qwen4-prefill16/README.md). The 8-row choice is deliberate. The 16-row version passed parity but gained only 1.57% prefill with Hermes on GB10. Revisit with new profiling evidence or a materially different design.

This guidance and the linked experiment directory are local to this checkout. Keep them out of commits unless the owner asks to publish them.
