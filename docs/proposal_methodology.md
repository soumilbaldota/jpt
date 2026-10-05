## 8. Methodology

*(Insert after §7; current §8–10 become §9–11.)*

**8.1 Measurement architecture (Fig. 1).** Each GPU machine runs two processes. vLLM serves the model through its OpenAI-compatible API. A separate measurement process generates load and reads energy. It never opens a CUDA context, so it adds no work to the GPU, and it reads the board's energy out-of-band through NVML. An orchestrator starts one vLLM server per (model, precision). It then runs every (repetition, batch, phase) against that server, shuffling the batch order in each repetition so thermal drift does not line up with batch size. The measurement process has three parts:
- *Load generator.* B closed-loop workers send 1,024-token prompts as token ids, with `ignore_eos` set so every response has exactly 1,024 tokens. Token counts come from the server's usage report, and streamed timestamps give TTFT and TPOT.
- *Energy meter.* A Zeus window over the measured interval gives the headline energy. The raw NVML energy counter is read at the window edges as a check on Zeus, and a 100 ms power trace serves as an independent cross-check.
- *Server-metrics scraper.* It reads vLLM's `/metrics` every second to confirm that the batch actually running equals B (no queueing or preemption). KV-cache capacity and the kernels vLLM selected (e.g. the FP8 weight-only fallback on the A6000) are read from its startup log. Batches that exceed KV capacity are skipped and replaced by the largest batch that fits.

**8.2 Run protocol and metrics (Fig. 2).** Each run measures 15 s of idle power with the model loaded, runs one unmeasured warmup wave, and then a measured window of at least 120 s. The window contains only whole requests, so energy and token counts cover exactly the same interval. Prefill-only runs (same prompts and batch, `max_tokens = 1`) give the prefill energy per request. We report:

- J/output-token = E / N_out
- idle-subtracted = (E − P_idle·T) / N_out
- decode-only = (E − n_req·E_prefill) / N_out

A run is valid only if the trace and the counter agree within 5%.

**8.3 NVML interfaces.** We use NVML directly (Python binding `pynvml`, plus Zeus). It runs inside our process, needs no root access or daemon, and costs well under a millisecond per call. nvidia-smi starts a new process for every query, and DCGM needs a host engine that is not available on the shared cluster or Colab.

| Interface | Returns | Use |
|---|---|---|
| `nvmlDeviceGetTotalEnergyConsumption` | Board energy in mJ since driver load (Volta and newer) | Primary energy: read by Zeus `ZeusMonitor.begin_window/end_window` and directly at the window edges |
| `nvmlDeviceGetPowerUsage` | Board power in mW (may be averaged over a window) | 100 ms trace; cross-check of the counter |
| `nvmlDeviceGetFieldValues` (`POWER_INSTANT`, `POWER_AVERAGE`) | Instantaneous vs averaged power (recent drivers) | Sensor characterisation (update period, step response) |
| `nvmlDeviceGetClockInfo`, `GetTemperature`, `GetMemoryInfo`, `GetUtilizationRates` | SM/memory clocks, temperature, memory used, utilisation | Context logged with each run; flags throttling |
| `nvmlDeviceGetEnforcedPowerLimit`, `GetComputeRunningProcesses`, `GetUUID` | Power cap, processes on the GPU, device identity | Same power cap on every run, no foreign processes, and the correct device (NVML ignores `CUDA_VISIBLE_DEVICES`, so we match by UUID) |

**8.4 Validating the sensor.** In week one we characterise the sensor on both GPUs using synthetic matmul loads, following Yang et al. [1]. We measure counter-vs-trace agreement at steady load, the update period of each reading, the step response (which reveals the averaging window), and square-wave loads at periods from 10 ms to 2 s. The square-wave test shows where readings start to diverge. We then require the first experiment (§7) to pass the 5% agreement check before starting the grid.

*Fig. 1. Measurement architecture: two processes on one GPU machine; energy is read out-of-band through NVML.*
*Fig. 2. One measured run, with the J/token definitions and the validity check.*
