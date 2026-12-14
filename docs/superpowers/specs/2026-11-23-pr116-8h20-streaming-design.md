# PR116 8-H20 streaming continuation design

## Goal

Continue the live Adaptive-Finish run from an immutable published checkpoint,
preserving its 149,092-target order, reward definition, 128-target optimizer
updates, validation boundaries, and total optimizer-step count while making the
eight assigned H20s useful concurrently.

## Runtime design

- Keep `products_per_round=128`; this remains the scientific optimizer unit.
- Group four consecutive optimizer units into one 512-target collection window.
- Start the learner update for unit N as soon as all 128 results for that exact
  ordered unit are durable. Collection of units N+1 through N+3 continues on
  the actor/scorer roles.
- All 512 samples use the actor version published before the window. The four
  updates therefore have behavior-policy lag 0, 1, 2, and 3 respectively; the
  recorded behavior probabilities remain the denominator used by clipped PO.
- Publish one checkpoint after the complete window. The checkpoint's
  `next_round` and `optimizer_step` advance by the actual number of 128-target
  units, including the final partial window.
- Preserve original target order inside every learner update. Completion order
  may affect only when an update becomes runnable, never which targets it uses.
- Sort learner slates by padded sequence length before packing, use a physical
  slate-row batch limit of 64, retain the 131,072 padded-token guard, use 48
  target workers per rank (bounded by the detected CPU quota), and raise the
  vLLM prefill scheduler allowance to 32,768 tokens.
- Serialize the six actor vLLM cold starts using attempt-scoped durable ready
  markers. An actor starts only after the preceding actor's complete EngineCore
  has answered its ready RPC; a fixed process-launch delay is insufficient
  because slow Ceph imports can otherwise converge into one simultaneous
  EngineCore launch.

## Continuation safety

- A new contract binds an immutable source contract and source checkpoint.
- The source checkpoint is verified against the source contract before loading.
- Restarts prefer checkpoints already published by the new contract; only a
  fresh output directory may bootstrap from the source checkpoint.
- Prior validation receipts before the continuation point are read from the
  source output, while new validation receipts are written to the new output.
- The live task is not stopped until the new code bundle, contract, and exact
  continuation checkpoint are statically verified.

## Verification ruling

The user explicitly requested no test or pilot run. No GPU smoke, subset,
pilot, or training/evaluation test will be launched. Verification is limited to
syntax, frozen-file hashes, contract invariants, checkpoint readback, and task
submission/runtime progress. The first real execution is the full continuation.

