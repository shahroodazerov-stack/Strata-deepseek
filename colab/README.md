# DeepSeek V4.1 Flash 1214 on a Colab A100 80 GB

[Open the experiment in Colab](https://colab.research.google.com/github/shahroodazerov-stack/Strata-deepseek/blob/deepseek-1214-performance/colab/DeepSeek1214.ipynb)

The target is **100 generated tokens per second for one conversation**. No A100 throughput has been measured yet. This branch starts at e4309aaf3, before Strata retired its DeepSeek engine. The main Strata setup wizard still targets 1017. Use this notebook for 1214.

## Before using a paid runtime

- The pinned [AtomicChat IQ1_M checkpoint](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/253fc5128d161f8824a2f3a52f7335dfdf71685f/IQ1_M) needs 231.47 GB. Allow at least 242 GB free on local disk for a clean start. Colab capacity varies. The notebook checks storage before fetching weights. A mounted remote drive can stall random reads.
- The seven shard headers describe 114.56 GB of routed experts, 110.60 GB of Engram embeddings and 6.32 GB of other tensors. Strata places popular experts in VRAM, uses system RAM and CPU for overflow, and reads Engram rows on demand. Actual speed depends on host RAM, CPU, PCIe and disk.
- The checkpoint is already quantized. The experiment preserves 384 experts and six choices per layer across 40 layers. It applies no further pruning or requantization. The tests compare against this same quantization. They cannot establish parity with DeepSeek's original weights.
- The notebook uses non-thinking text generation, greedy sampling, 8192 context, one GPU, 1536 MiB VRAM reserve and no DSpark. It skips downloading the separate drafter.

## Experiment

1. Build the local engine for SM80. Inspect the pinned shard headers with the actual packer and native pack report. This consumes about 42 MB of transfer and uses temporary sparse files. These contain no usable model.
2. Download and SHA-256 check each shard. Pack in place and run the Paris smoke test.
3. Collect a 1214 expert routing profile from separate sample text. Change the calibration texts to reflect your usual work. A profile only ranks expert placement. The benchmark freezes each profile.
4. Compare baseline, PCIe streaming, calibrated placement and their combination. Each mode starts one persistent process, warms up on two prompts and runs three measured pairs. The rate is generated tokens after the first divided by engine decode seconds. Loading and prompt processing are excluded. These short, repeated prompts measure warm performance. They do not predict every workload.
5. A mode needs a median improvement above 3% and identical generated token IDs on every measured trial. Streaming must show actual PCIe expert traffic. The notebook then checks teacher-forced scores against the baseline on three short held-out samples. It falls back if any top prediction changes or any target log probability shifts by more than 0.01. These are conservative experimental thresholds.
6. Use the selected configuration for independent prompts. Download the logs before the session ends. The result file records the speed candidate. A rejected quality report overrides it with baseline.

Each measured JSON contains token IDs, decoded text, prefill and decode times, and final STAT counters. Inspect vram_hit, cpu, pcie, disk_mb and engram_ms before changing kernels. At 100 tokens/s the total budget is 10 ms per token. Use a new runtime or a clean checkout for comparisons, and record the GPU model, host RAM, CPU and git revision.

## Model-free checks

From the checkout with Python 3.10+ and regex installed, run

```sh
python -m unittest discover -s colab
python colab/check_headers.py
```

The second command uses the public Hugging Face revision pinned in iq1.json. Add --engine /path/to/strata-dsv41 to check the native pack report as well. The standalone a100.py runner is a cold-start diagnostic that reloads the engine for each request. Use the notebook for persistent measurements and the held-out quality gate.
