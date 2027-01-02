# Validation records

[中文](validation.md) · [English](validation.en.md)

Ordered by recommended implementation priority; complete the tasks above first.

[Support](support.en.md) · [Acceptance criteria](testing.en.md#acceptance-criteria)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 7 selected official nodes | Partially verified | jittor: 6/7 passed, 0 skipped, 1 failed; torch: 7/7 passed, 0 skipped, 0 failed | Remaining official tests and distributed workers |
| CUDA | 7 selected official nodes | Partially verified | jittor: 5/7 passed, 1 skipped, 1 failed; torch: 6/7 passed, 1 skipped, 0 failed | Remaining official tests and distributed workers |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

Selected nodes: `tests/test_utils.py::UtilsTester::test_send_to_device`, `tests/test_utils.py::UtilsTester::test_listify`, `tests/test_optimizer.py::CPUOptimizerTester::test_accelerated_optimizer_pickling`, `tests/test_utils.py::UtilsTester::test_honor_type`, `tests/test_utils.py::UtilsTester::test_find_device`, `tests/test_utils.py::UtilsTester::test_pad_across_processes`, `tests/test_utils.py::UtilsTester::test_convert_to_fp32`

CUDA identifies the test environment. Upstream CPU tensors stay on CPU; the CPU-only optimizer test is skipped.

<a id="task-7e6f9886bced"></a>

## Text classification training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/nlp_example.py)

Recorded runs:

- `examples/nlp_example.py` (torch, cpu, world_size 1, no): **passed**; 1542.6s; log `8d36e93f518c65006e33d134ff9d33a4fc050a1a0f8c5c9966008a778b0be5e1`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/nlp_example.py --cpu --mixed_precision no`
- `examples/nlp_example.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 1912.3s; log `abd694aee33a109fe88601e055faaf8e79af8bfee06e17972b4bbc82adba0c95`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/nlp_example.py --cpu --mixed_precision no`
- `examples/nlp_example.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 1620.9s; log `f58011b5a2ed33b4b179ee712bd99f5d0733e95244ddfbb80662fa1b105429ce`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/nlp_example.py --mixed_precision no`

<a id="task-9f0ff3684dab"></a>

## Image classification training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `2be8a7ca63a3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `48f3e7267264` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/cv_example.py)

Recorded runs:

- `examples/cv_example.py` (jittor, cuda, world_size 1, no, run 1, framework source `2be8a7ca63a3`): **passed**; 43.6s; log `798f592dc1226d2cd5efd275547d48a86457f7668b5615a6f3a51ed5e07ef74f`; note: `Serial loader (fix #15) with the example num_workers=4; epochs 79.89/85.19/88.04. Duration includes the one-time JIT kernel build for the new source pin.`; `/home/yizhang/envs/jittor-accelerate-2be8a7c/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --mixed_precision no`
- `examples/cv_example.py` (jittor, cuda, world_size 1, no, run 2, framework source `2be8a7ca63a3`): **passed**; 42.4s; log `4e6cc62381dfd9b62471aa19635b9b184c9c3c676847439a5fdca5178774747f`; note: `Serial loader (fix #15) with the example num_workers=4; epochs 79.89/85.33/88.04.`; `/home/yizhang/envs/jittor-accelerate-2be8a7c/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --mixed_precision no`
- `examples/cv_example.py` (jittor, cuda, world_size 1, no, run 3, framework source `2be8a7ca63a3`): **passed**; 42.6s; log `c7dac6d190703375aa404a55fe790d6abc6f6f301e94b6c638a32e9e50d756d9`; note: `Serial loader (fix #15) with the example num_workers=4; epochs 79.89/85.19/88.04.`; `/home/yizhang/envs/jittor-accelerate-2be8a7c/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --mixed_precision no`
- `examples/cv_example.py` (jittor, cpu, world_size 1, no, framework source `2be8a7ca63a3`): **passed**; 523.9s; log `60d3b0496f4bdaf3286fe480ac460ab43392718f44d59eca4701a1dcecbef9c4`; note: `oneDNN v3.9.1 built from the pinned codeload asset into the run cache (JT_BUILD_USE_MKL=1), 16 CPUs (QOS maximum per GPU allocation), example num_workers=4 with the serial loader fix; timm resnet50d, 3680 Oxford Pets images. Epochs 79.89/85.19/88.04 match CUDA. Without oneDNN a 64-image step takes 535.7 s (~8.6 h/epoch).`; `/home/yizhang/envs/jittor-accelerate-2be8a7c/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --cpu --mixed_precision no`
- `examples/cv_example.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 11.9s; log `a6656abdc3ec446029b8ee8178b709a1a5f8da412e6425d09f3f321ee9ef9e66`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/cv_example.py', '--data_dir', '/home/yizhang/.local/state/jittor-accelerate/extras/pets', '--mixed`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /home/yizhang/.local/state/jittor-accelerate/extras/pets --mixed_precision no`
- `examples/cv_example.py` (torch, cuda, world_size 1, no): **passed**; 23.0s; log `e53cdb8eae95950293c64709ce2ac9cacaba14c187d8945b2a2d4be9626761f0`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/torch-py311/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/datasets/pets --mixed_precision no`
- `examples/cv_example.py` (jittor, cuda, world_size 1, no, framework source `4498ab1fd689`): **passed**; 54.0s; log `259dc18a43cc96c47ff874a98dbf005d6911d837c3d6f387c93bd8b0d9568256`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/jittor-py311/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/datasets/pets --mixed_precision no`
- `examples/cv_example.py` (jittor, cuda, world_size 1, no, framework source `57a8ac6af41f`): **passed**; 24.1s; log `e3f54273a3fe12346462ed91427626ee1821e550cc3a367d22b57fd7166512d1`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/jittor-py311/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/datasets/pets --mixed_precision no`
- `examples/cv_example.py` (jittor, cuda, world_size 1, no, framework source `48f3e7267264`): **passed**; 50.1s; log `87d11e8c9cd46367f11f3eba9a335660a1ad451594e9e32f3aef93d14dce0154`; note: `1-GPU strict FP32 resnet50d Oxford-IIIT Pets (cold JIT compile included); paired warm bench_cv.py median 45.09 ms vs PyTorch 58.84 ms (1.30x), wall 14.97 s vs 16.59 s (1.11x), max_loss_delta=4.77e-7`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/jittor-py311/bin/accelerate launch --num_processes 1 --mixed_precision no examples/cv_example.py --data_dir /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/datasets/pets --mixed_precision no`

- Per-step parity on cuda (identical weights and batch, 2 parameter tensors and input gradient): max abs delta 1.68e-08; atol 1e-05, rtol 0.0001; framework source `57a8ac6af41f`

- Note: epoch-level accuracy/f1 are not compared because the two frameworks draw the randomly initialised classifier head and the shuffle order from different RNG streams; the first-step parity above isolates numerical equivalence at the declared tolerance.

<a id="task-ebb201a6c982"></a>

## Training launch configuration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/config_yaml_templates)

Recorded runs:

- `examples/config_yaml_templates/run_me.py` (torch, cpu, world_size 1, no): **passed**; 251.3s; log `0d4763dbadc8fbbb2f91c5862c285f98f42098ce039c5ce3d9f9e7bc9d731c86`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cpu.yaml examples/config_yaml_templates/run_me.py`
- `examples/config_yaml_templates/run_me.py` (torch, cuda, world_size 1, no): **passed**; 12.9s; log `2770de7760331df959a5e81560a798c4ff7ebfcc56190c812cc7b7c04c2ee4b5`; `/home/yizhang/envs/accelerate-oracle-cuda/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cuda.yaml examples/config_yaml_templates/run_me.py`
- `examples/config_yaml_templates/run_me.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 4.7s; log `23c7be08899613b2da6e4ccc8d6979b4a98817e6f64af3d831ee4c1dbb338596`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cpu.yaml examples/config_yaml_templates/run_me.py`
- `examples/config_yaml_templates/run_me.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 5.2s; log `a1b11f83515c4605210bd83d63a4f659720f35ee15e72dd6b1f69d365e2a1078`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no --config_file /home/yizhang/.local/state/jittor-accelerate/configs/cuda.yaml examples/config_yaml_templates/run_me.py`

<a id="task-4d78c33f6365"></a>

## Gradient accumulation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/gradient_accumulation.py)

Recorded runs:

- `examples/by_feature/gradient_accumulation.py` (torch, cpu, world_size 1, no): **passed**; 312.4s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`
- `examples/by_feature/gradient_accumulation.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 47.0s; log `aa39ea834290fd6f4ea0620d27a1878d054a81630e74551047a5017d3891ee75`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --cpu --mixed_precision no --gradient_accumulation_steps 2`
- `examples/by_feature/gradient_accumulation.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 19.7s; log `709c543dfb6bf1a85fa3114ee13fc9802f5424952fa5b112bcb5edbd3985e9f7`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/gradient_accumulation.py --mixed_precision no --gradient_accumulation_steps 2`

<a id="task-23ec68d05d8c"></a>

## Checkpoint saving and restoration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/checkpointing.py)

Recorded runs:

- `examples/by_feature/checkpointing.py` (torch, cpu, world_size 1, no): **passed**; 246.7s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --cpu --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`
- `examples/by_feature/checkpointing.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 49.8s; log `9c323b542b0366af6133d2a67df7625243d39372a5a7f40cec23a5db88ca2bcc`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --cpu --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`
- `examples/by_feature/checkpointing.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 18.4s; log `c1200651c2ea7ace25fbf57c8bc291b80d3dbd05a84f7ed4d5678bf518a09591`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/checkpointing.py --mixed_precision no --checkpointing_steps epoch --output_dir /home/yizhang/.local/state/jittor-accelerate/output/checkpointing`

<a id="task-3d37e4862cb5"></a>

## Experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/tracking.py)

Recorded runs:

- `examples/by_feature/tracking.py` (torch, cpu, world_size 1, no): **passed**; 247.6s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --cpu --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`
- `examples/by_feature/tracking.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 48.0s; log `01c16feb72bd191c60e5ba4d75cecb7aeff49a276d76153ee1cbe599cfb08110`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --cpu --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`
- `examples/by_feature/tracking.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 13.7s; log `6fc315ba7f9284e28afed03adbe59a9e10676b8c0f3a049804752b1c5b2834b8`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/tracking.py --mixed_precision no --with_tracking --project_dir /home/yizhang/.local/state/jittor-accelerate/output/tracking`

<a id="task-001b150cf380"></a>

## Multiprocess metrics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/multi_process_metrics.py)

Recorded runs:

- `examples/by_feature/multi_process_metrics.py` (torch, cpu, world_size 1, no): **passed**; 23.1s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --cpu --mixed_precision no`
- `examples/by_feature/multi_process_metrics.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 44.0s; log `02831881835b4977b75fc4aecf16c23ff9a0868553d7a431b98b5512a65ca70e`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --cpu --mixed_precision no`
- `examples/by_feature/multi_process_metrics.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 11.9s; log `0f58ea89c4444ac199cdb39b06f0335eda6a1b81bd623b1edfc8d49034fbe4e6`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/multi_process_metrics.py --mixed_precision no`

<a id="task-623b36d9ba4d"></a>

## Early stopping

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/early_stopping.py)

Recorded runs:

- `examples/by_feature/early_stopping.py` (torch, cpu, world_size 1, no): **passed**; 372.8s; log `76b0bca84e2173ce29b9f8b9ac283a7648d6feea4a1e30a41fd9ae82948b8a6a`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --cpu --mixed_precision no`
- `examples/by_feature/early_stopping.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 129.4s; log `bf1c3fd9b59bdaa73a75b6aa84f7fa94c36bd14bd48eabc04aab686902f7e3ba`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --cpu --mixed_precision no`
- `examples/by_feature/early_stopping.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 722.5s; log `139929f3d7329a9dcbc350c2c2f36481b9eb087faebbb14470b6887abad0faf5`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/early_stopping.py --mixed_precision no`

<a id="task-3c2931c28157"></a>

## Cross-validation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/cross_validation.py)

Recorded runs:

- `examples/by_feature/cross_validation.py` (torch, cpu, world_size 1, no): **passed**; 1778.9s; log `9b239dba0df883908c29c2fc6c49dfe29614109a3217ac5e7b5c7592983701e1`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --cpu --mixed_precision no --num_folds 2`
- `examples/by_feature/cross_validation.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 2168.5s; log `ce30a2cfcf6878922579b7f74465bd3bef7fe73b1530fe12c4c2f8ad0e3617b6`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --cpu --mixed_precision no --num_folds 2`
- `examples/by_feature/cross_validation.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 441.8s; log `0be1097b6cd8d710d63910308e704423e93ba2fc1f5da7ad18a7cedea9f34372`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/cross_validation.py --mixed_precision no --num_folds 2`

<a id="task-86bf164d410a"></a>

## Adaptive batch sizing and memory management

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/memory.py)

Recorded runs:

- `examples/by_feature/memory.py` (torch, cpu, world_size 1, no): **passed**; 22.7s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/memory.py --cpu --mixed_precision no`
- `examples/by_feature/memory.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 43.7s; log `55241b007bff139e74407f4557c45a9b29c40a5471bf2fee8f12be20d0987f2f`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/memory.py --cpu --mixed_precision no`
- `examples/by_feature/memory.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 11.8s; log `1a2ffff9309f042138ffccb37694f58876958403eee9bdc66689ff94723f640b`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/memory.py --mixed_precision no`

<a id="task-7380eb5eb7ea"></a>

## DeepSpeed configured training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/deepspeed_with_config_support.py)

Recorded runs:

- `examples/by_feature/deepspeed_with_config_support.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 78.5s; log `bd77f6637dfe7632ef65cce2bf53267f3830ab8c325cb4f439ee2804f8c0a91e`; `/home/yizhang/envs/jittor-accelerate/bin/python /home/yizhang/.local/state/jittor-accelerate/wrappers/deepspeed_zero2_cpu.py examples/by_feature/deepspeed_with_config_support.py --config_name /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/tiny-gpt2 --tokenizer_name bert-base-cased --train_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/corpus.txt --validation_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/validation.txt --block_size 64 --per_device_train_batch_size 2 --per_device_eval_batch_size 2 --max_train_steps 2 --num_train_epochs 1 --learning_rate 5e-4 --lr_scheduler_type linear --num_warmup_steps 1 --output_dir /home/yizhang/.local/state/jittor-accelerate/output/deepspeed-zero2`
- `examples/by_feature/deepspeed_with_config_support.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 305.1s; log `52f51ebc405cd2db330c270e7b55aa0cd9d65b3367a5aaa7841a43751812c87b`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/deepspeed_with_config_support.py --config_name /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/tiny-gpt2 --tokenizer_name bert-base-cased --train_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/corpus.txt --validation_file /home/yizhang/.local/state/jittor-accelerate/assets/deepspeed-zero2/validation.txt --block_size 64 --per_device_train_batch_size 2 --per_device_eval_batch_size 2 --max_train_steps 2 --num_train_epochs 1 --learning_rate 5e-4 --lr_scheduler_type linear --num_warmup_steps 1 --output_dir /home/yizhang/.local/state/jittor-accelerate/output/deepspeed-zero2-cuda`

<a id="task-2b5614e83908"></a>

## FSDP training and peak memory tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 2, precision no | Verified | Jittor `48f3e7267264` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/fsdp_with_peak_mem_tracking.py)

Recorded runs:

- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 7.5s; log `175714eac6879875ca5d376af3f9fe5c4232398b809c3057f2f01af30eb0bafd`; error `ValueError: 1 is not a valid ShardingStrategy`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/fsdp_with_peak_mem_tracking.py --cpu --mixed_precision no --model_name_or_path bert-base-cased`
- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.2s; log `a0899ac6eca2a49867d9c93179d2ab155d0e50e6f6a7560d601a76136d680969`; error `ValueError: 1 is not a valid ShardingStrategy`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/fsdp_with_peak_mem_tracking.py --mixed_precision no --model_name_or_path bert-base-cased`
- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cuda, world_size 2, no, framework source `2be8a7ca63a3`): **passed**; 3634.8s; log `257ae01a3500773f976800c58704e98a4f558a6763b5610d78c3b00c5f066883`; note: `2-rank FSDP2 via accelerate launch --no_python and a per-rank wrapper. Requires per-rank JITTOR_HOME (the build lock is at the cache root) and auto_graph_replay=0 (a captured no_grad forward containing FSDP2 all-gathers hangs the peer). Declared framework patch: uyzhang/jittor PR #16 (compat/torch/distributed_cli/run.py), merged into the integration branch but not in the 2be8a7c pin.`; `/home/yizhang/envs/jittor-accelerate-2be8a7c/bin/accelerate launch --no_python --num_processes 2 --mixed_precision no --use_fsdp --fsdp_version 2 /home/yizhang/.local/state/jittor-accelerate-dist-run/rank_wrapper.sh examples/by_feature/fsdp_with_peak_mem_tracking.py --model_name_or_path bert-base-cased --output_dir /home/yizhang/.local/state/jittor-accelerate-dist-run/output/fsdp2-evidence-final`
- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (torch, cuda, world_size 1, no): **passed**; 43.9s; log `ee75161c4ee9cb879b5fcf383e690c6b6c79ecc34a9c1453af5569069c7294bc`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/torch-py311/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/fsdp_with_peak_mem_tracking.py --mixed_precision no --model_name_or_path bert-base-cased`
- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cuda, world_size 1, no, framework source `57a8ac6af41f`): **passed**; 55.6s; log `5814ce584e03bdfed2e2f73f352ee83147707135a303be665c98fde601945699`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/jittor-py311/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/fsdp_with_peak_mem_tracking.py --mixed_precision no --model_name_or_path bert-base-cased`
- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cuda, world_size 1, no, run 1, framework source `57a8ac6af41f`): **passed**; 45.0s; log `510578cdb0166d79c1ac71270bb865fb22b96d804448134bfbe600adbebf7039`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/jittor-py311/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/fsdp_with_peak_mem_tracking.py --mixed_precision no --model_name_or_path bert-base-cased`
- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (jittor, cuda, world_size 2, no, framework source `48f3e7267264`): **passed**; 762.9s; log `455dd907c2a859b21fc49082d7bea11c9e80129cc27de09ee957e3fadefa1bdd`; note: `2-GPU FSDP2 default auto_flush_ops=128 strict FP32 bert-base-cased; pre-train 206 MB vs PyTorch 210 MB, train peak 2082/2082/2006 MB vs 2503/2544/2550 MB, eval peak 1107 MB vs 1570 MB, epoch 2 acc/F1 0.8333/0.8828 vs 0.8431/0.8904 (cold JIT compile included)`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/jittor-py311/bin/accelerate launch --num_processes 2 --mixed_precision no --use_fsdp --fsdp_version 2 --main_process_port 29572 examples/by_feature/fsdp_with_peak_mem_tracking.py --mixed_precision no --model_name_or_path bert-base-cased`
- `examples/by_feature/fsdp_with_peak_mem_tracking.py` (torch, cuda, world_size 2, no): **passed**; 70.2s; log `f1014e641f7a7e756617be8d034ca59cb4b5ef253183c14baeea333f926ccc2e`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/torch-py311/bin/accelerate launch --num_processes 2 --mixed_precision no --use_fsdp --fsdp_version 2 --main_process_port 29543 examples/by_feature/fsdp_with_peak_mem_tracking.py --mixed_precision no --model_name_or_path bert-base-cased`

<a id="task-4c87855a4d6a"></a>

## Local SGD training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/local_sgd.py)

Recorded runs:

- `examples/by_feature/local_sgd.py` (torch, cpu, world_size 1, no): **passed**; 26.5s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --cpu --mixed_precision no --local_sgd_steps 2`
- `examples/by_feature/local_sgd.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 43.9s; log `4288ffa7773d662788c0a02f6f86c6f8d99f23201b7ad11227b36aa1b7ee4e06`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --cpu --mixed_precision no --local_sgd_steps 2`
- `examples/by_feature/local_sgd.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 11.8s; log `c198eb4abdde7957796e52ba20249c621cbf8164df66d560aeddab362effe0b3`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/local_sgd.py --mixed_precision no --local_sgd_steps 2`

<a id="task-1ec97a9a830a"></a>

## DDP communication hooks

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/ddp_comm_hook.py)

Recorded runs:

- `examples/by_feature/ddp_comm_hook.py` (torch, cpu, world_size 1, no): **passed**; 319.1s; log `05b88ea2a08647506a0d8156773127fc9f96f2c3d56824b5937e413787ecb0e7`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --cpu --mixed_precision no`
- `examples/by_feature/ddp_comm_hook.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 44.0s; log `da6d98082d0905eea07b1bc1a325b90553bc2db3136d46202d1d226b01ac7a31`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --cpu --mixed_precision no`
- `examples/by_feature/ddp_comm_hook.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 11.7s; log `e3429cdfbd6f93dc6b1794a40e81efc020d00312c7cbf714b629ac8c22132c04`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/ddp_comm_hook.py --mixed_precision no`

<a id="task-7f52ce8b0a9e"></a>

## Schedule-free optimization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/schedule_free.py)

Recorded runs:

- `examples/by_feature/schedule_free.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 60.6s; log `77aa0d26cb8bd718baa8f7ffe81a7c5f016ab306dbbc5895a72381839bdf58cf`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/schedule_free.py --cpu --mixed_precision no`
- `examples/by_feature/schedule_free.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 90.2s; log `51939402024faf043f6f2c3c018799e2c45b3f619740d785b9d7b092a800f61c`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/schedule_free.py --mixed_precision no`

<a id="task-49a7112ea6c8"></a>

## FSDP2 multidimensional parallel training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 2, precision bf16 | Verified | Jittor `48f3e7267264` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/nd_parallel.py)

Recorded runs:

- `examples/fsdp2/nd_parallel.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.7s; log `f10eb0a35c623651173ada5dd2c443560d86069c5b094d6eb6c07acb7730689d`; error `OSError: We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached files.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/nd_parallel.py`
- `examples/fsdp2/nd_parallel.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.0s; log `c30ca173834fdfa15daded81f6eb95a0be6ee237ce0266d5ce66d0801a9da017`; error `OSError: We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached files.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/fsdp2/nd_parallel.py`
- `examples/fsdp2/nd_parallel.py` (jittor, cuda, world_size 2, bf16, framework source `48f3e7267264`): **passed**; 60.6s; log `7a8892b2d1e8edb05ad1f9bbd1ffe50c4f00e0a2f63041db4e0beddc6dd4e3ca`; note: `2-GPU FSDP2 dp-shard-size=2 bf16 SmolLM2-135M; saved model.safetensors matches PyTorch 2-GPU oracle across all 272/272 tensors (538,090,408 B, max_abs=2.43e-6)`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/jittor-py311/bin/accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 --main_process_port 29571 examples/fsdp2/nd_parallel.py --dp-shard-size 2 --sequence-length 128 --num-steps 6 --checkpoint-frequency 100 --model-name HuggingFaceTB/SmolLM2-135M --save-dir /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/round50/m05/out-jittor`
- `examples/fsdp2/nd_parallel.py` (torch, cuda, world_size 2, bf16): **passed**; 217.0s; log `9d701f0ad3fbd364adbeaf38c0346cf478387b9394c8bb1176b4ad243d594e99`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/torch-py311/bin/accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 --main_process_port 29542 examples/fsdp2/nd_parallel.py --dp-shard-size 2 --sequence-length 128 --num-steps 6 --checkpoint-frequency 100 --model-name HuggingFaceTB/SmolLM2-135M --save-dir /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/round48/m05_e9c108ef8/out-torch`

<a id="task-0344e22be5da"></a>

## Remote multi-GPU launch

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/multigpu_remote_launcher.py)

Recorded runs:

- `examples/multigpu_remote_launcher.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 6.4s; log `9130442725e86121bd53e51b767b29a5170aae5e03bb1641219e01776b571798`; error `ModuleNotFoundError: No module named 'runhouse'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/multigpu_remote_launcher.py --cpu --mixed_precision no`
- `examples/multigpu_remote_launcher.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 3.8s; log `9af43d7c440a9b9b4a0c0d5b56093a583dc620858648951e480c46d928471af0`; error `ModuleNotFoundError: No module named 'runhouse'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/multigpu_remote_launcher.py --mixed_precision no`

<a id="task-4679193ca76a"></a>

## Megatron GPT pretraining

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/megatron_lm_gpt_pretraining.py)

Recorded runs:

- `examples/by_feature/megatron_lm_gpt_pretraining.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 9.2s; log `5ad89aa7f57fc391f73a184e7e59b5fb62cea1abf6d99b046cbd0c4d149d1ac5`; error `ValueError: Need either a dataset name or a training/validation file.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/megatron_lm_gpt_pretraining.py`
- `examples/by_feature/megatron_lm_gpt_pretraining.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.9s; log `943f757f1c991a21e82e61c0a990fcc11364dfa9f810ed46807d491113a2e726`; error `ValueError: Need either a dataset name or a training/validation file.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/megatron_lm_gpt_pretraining.py`

<a id="task-a1961a4bd7da"></a>

## Distributed text generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/phi2.py)

Recorded runs:

- `examples/inference/distributed/phi2.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 562.4s; log `e5396443a9fdc7c1605c180531b116898b9b13eb624c87ae2907fd2e853b7338`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/phi2.py`
- `examples/inference/distributed/phi2.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 335.7s; log `996718f01b3fc2adfb7e691f250ed163aee9e337018626382eceeda6a68e66eb`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/distributed/phi2.py`

<a id="task-53d4b7b93f49"></a>

## Distributed image generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 2, precision no | Verified | Jittor `b3f8c3ee832d` 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_image_generation.py)

Recorded runs:

- `examples/inference/distributed/distributed_image_generation.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.6s; log `4f0c2e8e8e852a87c9d83672ddcbcbdff85ebefdd18fbdee8dd896874beee05f`; error `ModuleNotFoundError: No module named 'diffusers'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_image_generation.py`
- `examples/inference/distributed/distributed_image_generation.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 6.0s; log `a6e602294010f969432218579ec34802686ceea092b6321d242269d32452993c`; error `ModuleNotFoundError: No module named 'diffusers'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_image_generation.py`
- `examples/inference/distributed/distributed_image_generation.py` (torch, cuda, world_size 2, no): **passed**; 16.5s; log `2681414e005f6ff6d6c6b3af02aae07b5cb3ac44a976182581b55dbfe8e97873`; note: `2-GPU RTX 4090 PyTorch 2.11.0+cu128 oracle for SD1.5 (fp16, 4 steps). External wrapper bounds nateraw/parti-prompts to train[:4] (upstream split has 7 prompts >255 chars triggering Linux ENAMETOOLONG on image_{prompt}.png) and isolates output CWD.`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/torch-py311/bin/accelerate launch --multi_gpu --no_python --num_processes 2 --mixed_precision no --main_process_port 29672 /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/round52/m06_wrapper.sh examples/inference/distributed/distributed_image_generation.py --ckpt_id stable-diffusion-v1-5/stable-diffusion-v1-5 --save_dir /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/round52/m06/torch-work/out --batch_size 2 --num_inference_steps 4 --dtype fp16`
- `examples/inference/distributed/distributed_image_generation.py` (jittor, cuda, world_size 2, no, framework source `b3f8c3ee832d`): **passed**; 26.8s; log `caffd450ca2bbd005167373c27ba50a1cfd40a93552956829fd6de43266be045`; note: `Unpatched Jittor b3f8c3ee832d (includes merged #19741) 2-GPU RTX 4090 warm run for SD1.5 (fp16, 4 steps); 4/4 512x512 RGB PNGs, shared-latent strict-FP32 pixel parity max_u8=1/255 cos=1.000000 (FP16 cos>=0.9989) with safety_checker ON, zero fallbacks. External wrapper bounds nateraw/parti-prompts to train[:4] (upstream split has 7 prompts >255 chars triggering Linux ENAMETOOLONG on image_{prompt}.`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/jittor-py311/bin/accelerate launch --multi_gpu --no_python --num_processes 2 --mixed_precision no --main_process_port 29684 /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/round52/m06_wrapper.sh examples/inference/distributed/distributed_image_generation.py --ckpt_id stable-diffusion-v1-5/stable-diffusion-v1-5 --save_dir /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/round52/m06/jittor-warm-work/out --batch_size 2 --num_inference_steps 4 --dtype fp16`

<a id="task-464ec7825ae2"></a>

## Distributed speech generation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 2, precision no | Verified | Jittor `b3f8c3ee832d` 1/1 passed | Other variants and configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/distributed_speech_generation.py)

Recorded runs:

- `examples/inference/distributed/distributed_speech_generation.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 12.5s; log `0cac3c696334b479474c518cf4cc8bb329d66e51cc84c96f4d7fc51eea50bcd9`; error `OSError: We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached files.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_speech_generation.py`
- `examples/inference/distributed/distributed_speech_generation.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.0s; log `63cb2f30135fcd8ee8dd78c32494c0b7d50e8c2e81dd97a0d14497b6f404af9c`; error `OSError: We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached files.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/distributed/distributed_speech_generation.py`
- `examples/inference/distributed/distributed_speech_generation.py` (torch, cuda, world_size 2, no): **passed**; 14.4s; log `586f3adb107eabfda5053c07292e6e411ee763f399027fe9bc3277b70d1bbbdf`; note: `2-GPU RTX 4090 PyTorch 2.11.0+cu128 oracle for facebook/mms-tts-eng on svjack/pokemon-blip-captions-en-zh train[:16].`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/torch-py311/bin/accelerate launch --multi_gpu --num_processes 2 --mixed_precision no --main_process_port 29671 examples/inference/distributed/distributed_speech_generation.py --output_path /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/round52/m07/torch-out --batch_size 4 --num_workers 2 --dataset_split train[:16]`
- `examples/inference/distributed/distributed_speech_generation.py` (jittor, cuda, world_size 2, no, framework source `b3f8c3ee832d`): **passed**; 14.8s; log `86945c2e6fef85fc842ce164d50517202c98d65f94112473d19275beb5055b6f`; note: `Unpatched Jittor b3f8c3ee832d (includes merged #19736 & #19740) 2-GPU RTX 4090 warm run for facebook/mms-tts-eng on svjack/pokemon-blip-captions-en-zh train[:16]; 16/16 WAVs + metadata, deterministic waveform parity mean_abs=1.27e-06 max_abs=5.62e-05 cos=1.000000 vs PyTorch 2.11.0+cu128, zero fallbacks.`; `/mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/envs/jittor-py311/bin/accelerate launch --multi_gpu --num_processes 2 --mixed_precision no --main_process_port 29682 examples/inference/distributed/distributed_speech_generation.py --output_path /mnt/atlas/ShareStorage/jittor-lab-cache/_state/jittor-accelerate/round52/m07/jittor-warm-out --batch_size 4 --num_workers 2 --dataset_split train[:16]`

<a id="task-a795cb3d2f46"></a>

## Distributed image understanding

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/florence2.py)

Recorded runs:

- `examples/inference/distributed/florence2.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.4s; log `b09cc4c4f6cfce9ae26199a22ce807ae5ebfc539f2709c992df90843edb0e6da`; error `ModuleNotFoundError: No module named 'webdataset'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/florence2.py`
- `examples/inference/distributed/florence2.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 5.3s; log `3383a7dccc700e1ec4a67c8414a3951de3a84fcfdeef37c247d74f8ff4cce4ed`; error `ModuleNotFoundError: No module named 'webdataset'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/distributed/florence2.py`

<a id="task-e740c0a25ef2"></a>

## Distributed video understanding

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/distributed/llava_next_video.py)

Recorded runs:

- `examples/inference/distributed/llava_next_video.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 11.3s; log `d3ce91f66337a6748369a05a8563d11979c88432e84bc9d95012ca667e33931e`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/inference/distributed/llava_next_video.py']' returned non-zero exit status 1.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/distributed/llava_next_video.py`
- `examples/inference/distributed/llava_next_video.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.0s; log `a17077d487d16126f6c79e633a320b9e5adaa1910e0b1c24217579e816ac4f40`; error `subprocess.CalledProcessError: Command '['/home/yizhang/envs/jittor-accelerate/bin/python', 'examples/inference/distributed/llava_next_video.py']' returned non-zero exit status 1.`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/distributed/llava_next_video.py`

<a id="task-08407fa1e6f4"></a>

## Pipeline-parallel inference

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/tree/623cc0ba588d192c77758939a6e340adf07edd4f/examples/inference/pippy)

Recorded runs:

- `examples/inference/pippy/bert.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 422.7s; log `348ea2aa275049dfbb2f7aa955f58de021118a1828e00070ecb500b6e8dcaca1`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/inference/pippy/bert.py`
- `examples/inference/pippy/bert.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 12.1s; log `fa6b92acebe671b63e5c1cb35aa9ff7f2c7d35e194bb6521ffdd767dd11661f0`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/inference/pippy/bert.py`

<a id="task-f8a0ebb425bf"></a>

## FSDP2 FP8 training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Blocked | Jittor `8ba6624df0f3` 0/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/fsdp2/fsdp2_fp8.py)

Recorded runs:

- `examples/fsdp2/fsdp2_fp8.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 8.2s; log `66877316977702011539cb1a5baba72b64152faac19f5bcc2542317b21f0c90b`; error `ModuleNotFoundError: No module named 'torchao'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/fsdp2/fsdp2_fp8.py --cpu --mixed_precision no`
- `examples/fsdp2/fsdp2_fp8.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **failed**; 6.0s; log `a5ae5fbdcfc01dfa6e07acc6c8ae6bd6304146c3cdd9458d40f22ec3d1777ca9`; error `ModuleNotFoundError: No module named 'torchao'`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/fsdp2/fsdp2_fp8.py --mixed_precision no`

<a id="task-379971ccd6ab"></a>

## Training profiling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| CUDA | 1 official example, world_size 1, precision no | Verified | Jittor `8ba6624df0f3` 1/1 passed | Pending rerun on `b3f8c3ee832d` |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/huggingface/accelerate/blob/623cc0ba588d192c77758939a6e340adf07edd4f/examples/by_feature/profiler.py)

Recorded runs:

- `examples/by_feature/profiler.py` (torch, cpu, world_size 1, no): **passed**; 289.1s; log `e5aa007be69f6c89ea8fd99d9bdb9482642f61cadc5be089c5e7e0e067e03b5c`; `/home/yizhang/.local/state/jittor-accelerate/oracle/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --cpu --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`
- `examples/by_feature/profiler.py` (jittor, cpu, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 46.4s; log `46398a80a70de385f2c58609010eb055f9dadadb98de6986470788822bef4a7d`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --cpu --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --cpu --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`
- `examples/by_feature/profiler.py` (jittor, cuda, world_size 1, no, framework source `8ba6624df0f3`): **passed**; 13.8s; log `23419c01a8ef4f6dc6df7ec364d78f8eb92c7eca976b125f6e1fce89071216c8`; `/home/yizhang/envs/jittor-accelerate/bin/accelerate launch --num_processes 1 --mixed_precision no examples/by_feature/profiler.py --mixed_precision no --output_trace_dir /home/yizhang/.local/state/jittor-accelerate/output/profiler --profile_memory`

<a id="offline-training"></a>

## Local training comparison

[examples/offline_training.py](../examples/offline_training.py)

| Device | Selected configuration | Result | Evidence | Not covered |
|---|---|---|---|---|
| CUDA | float32, batch=4, width=2, 3 steps | Partially verified | L3; max abs error=0; atol=1e-06, rtol=1e-05; fallback=0; `b3f8c3ee832d` | Distributed execution and other sizes/dtypes |
| CPU | float32, batch=4, width=2, 3 steps | Partially verified | L3; max abs error=0; atol=1e-06, rtol=1e-05; fallback=0; `b3f8c3ee832d` | Distributed execution and other sizes/dtypes |

CUDA: synchronized steps, 20 warmups, median of 9 × 30 steps. Compilation covers forward and loss only.

| Runtime | First step (ms) | Steady (ms/step) | Max abs error vs Jittor |
|---|---|---|---|
| jittor | 8533.069 | 0.804 | — |
| torch_eager | 132.098 | 0.592 | 0 |
| torch_compile | 3735.641 | 0.737 | 5.96e-08 |

CPU: synchronized steps, 20 warmups, median of 9 × 30 steps. Compilation covers forward and loss only.

| Runtime | First step (ms) | Steady (ms/step) | Max abs error vs Jittor |
|---|---|---|---|
| jittor | 4553.159 | 0.725 | — |
| torch_eager | 48.111 | 0.393 | 0 |
| torch_compile | 6638.969 | 0.504 | 5.96e-08 |

<a id="training-protocols"></a>

## Local training and scaler protocols

These local contracts do not grant official example support.

| Runtime | Device | Passed / skipped / failed | CUDA launch blocking | Framework source | Evidence |
|---|---|---|---|---|---|
| jittor | cuda | 25 / 0 / 0 | 0 | `b3f8c3ee832da50321a851e6ae713b33c0acd3be` | `3b9e982898884981d22097cbe81fa9e962afe1a26bd045d8d69823aabed56264` |
| torch | cuda | 25 / 0 / 0 | 0 | `native` | `4b53c8c615b562676a20d93f6034d875120f9d74107d71bb78887ed22adf7312` |
| jittor | cpu | 23 / 2 / 0 | 0 | `b3f8c3ee832da50321a851e6ae713b33c0acd3be` | `1e38bd3797a64b9fb163a40228fbfce97c4cff057441bcdd13e5d475bd3a1603` |
| torch | cpu | 23 / 2 / 0 | 0 | `native` | `8a909c44d06013a9b6c98e2de1d214be3ae86ac8bf1ee18ecdd8c8188cb4040b` |

<a id="execution-results"></a>

## Execution evidence

- CUDA jittor: 5/7 passed, 1 skipped, 1 failed; upstream 1.10.1; framework 2.0.0 `b3f8c3ee832da50321a851e6ae713b33c0acd3be`; NVIDIA GeForce RTX 4090 8e91f021-4088-21ea-f10b-36987a5b20c9; SHA256 `6dea5857a18919343b4e75c4abc330656501ff7110df73b67bcb548fa15b1e29`.
  - `tests/test_utils.py::UtilsTester::test_convert_to_fp32`: NotImplementedError: Jittor's torch compatibility layer does not implement torch.compile(fullgraph=True)
- CUDA torch: 6/7 passed, 1 skipped, 0 failed; upstream 1.10.1; framework 2.11.0+cu128 `native`; NVIDIA GeForce RTX 4090 8e91f021-4088-21ea-f10b-36987a5b20c9; SHA256 `40f109cd99e2ccb5c83e179f696bb5a79569ad6d53d0e05448dbce4ee76e931b`.
- CPU jittor: 6/7 passed, 0 skipped, 1 failed; upstream 1.10.1; framework 2.0.0 `b3f8c3ee832da50321a851e6ae713b33c0acd3be`; AMD EPYC 7543 32-Core Processor cscg-qh01; SHA256 `d79b807d505955ce69ad1ccc86b3da48f4fb7db65f7567a0244100813fa49edf`.
  - `tests/test_utils.py::UtilsTester::test_convert_to_fp32`: NotImplementedError: Jittor's torch compatibility layer does not implement torch.compile(fullgraph=True)
- CPU torch: 7/7 passed, 0 skipped, 0 failed; upstream 1.10.1; framework 2.11.0+cu128 `native`; AMD EPYC 7543 32-Core Processor cscg-qh01; SHA256 `e6b50fb8dec599574ac38029c21630c05780f33129af336a825681066b6f5300`.

Earlier results (excluded from current status):

- CPU jittor: 5/7 passed, 0 skipped, 2 failed; `8ba6624df0f3372d4375a8d418f985c93cca9c45`; SHA256 `2fffbe50f90d654faf559d4526c42a119a5ba8b901cb79f53cd04a7d49aa2767`.
- CPU torch: 7/7 passed, 0 skipped, 0 failed; `native`; SHA256 `e8efbb9f663b43c80244012305472c763e26fc7075de8072c57f0eaf5d459334`.
- `tests/test_utils.py::UtilsTester::test_pad_across_processes`: [Nested tensors lack full Tensor identity (KI-COMPAT-003)](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/agent/manuals/known-issues.md#ki-compat-003-a-nested-tensor-is-not-a-tensor)
- `tests/test_utils.py::UtilsTester::test_convert_to_fp32`: [torch.compile(fullgraph=True) is not implemented](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/compat/torch/installers/compiler.py#L48)

Earlier results (excluded from current status):

- CPU jittor: 5/7 passed, 0 skipped, 2 failed; `5683a577147dfe23ddb0fe9a6a414d165d97fb59`; SHA256 `f11c8c7071e6c6a51ba1a7ffabdd43e5db3f7be5786778690d0305418d4a8b1b`.
- CPU torch: 7/7 passed, 0 skipped, 0 failed; `native`; SHA256 `68908be8d452ff657a0a3e16fe10544ac315742425a5aaf2b41f35ac87ab01ea`.
- CUDA jittor: 4/7 passed, 1 skipped, 2 failed; `5683a577147dfe23ddb0fe9a6a414d165d97fb59`; SHA256 `5f2b35368aa8dc71d722893774c51052e6316073112f020b320e3094692f77d5`.
- CUDA torch: 6/7 passed, 1 skipped, 0 failed; `native`; SHA256 `f5e3fe27dc05b399883de06ef8cadc582532a80a279350c9b5fa8c7001a3f9ed`.

Earlier results (excluded from current status):

- CPU jittor: 6/7 passed, 0 skipped, 1 failed; `4498ab1fd6893b40d0af588facd1630d68eaec11`; SHA256 `0e9bebb64033a2e843c94baaeef74620e89d9a8755f9414f7945e4dba54c7bbc`.
- CPU torch: 7/7 passed, 0 skipped, 0 failed; `native`; SHA256 `9ff69115c619c8e0477235b646a5a2216ae2c98b70c5fa7b350209af44cb1acd`.
- CUDA jittor: 5/7 passed, 1 skipped, 1 failed; `4498ab1fd6893b40d0af588facd1630d68eaec11`; SHA256 `2a909b712968e88aace059d23e9d421b646addc35684c080aa6c7fed335f87b9`.
- CUDA torch: 6/7 passed, 1 skipped, 0 failed; `native`; SHA256 `0e06a35b205359417fd73a69d5752bd43ee404eb1041e95a3a05a624af751190`.
- `tests/test_utils.py::UtilsTester::test_convert_to_fp32`: [torch.compile(fullgraph=True) is not implemented](https://github.com/Jittor/jittor/blob/4498ab1fd6893b40d0af588facd1630d68eaec11/compat/torch/installers/compiler.py)

Earlier results (excluded from current status):

- CPU jittor: 6/7 passed, 0 skipped, 1 failed; `57a8ac6af41ff5693435e4735bee36487a78eab6`; SHA256 `6e746e5dc4e6de3d493f77a99c0ee5e622ff06821ab81223533c62c08b0df399`.
- CPU torch: 7/7 passed, 0 skipped, 0 failed; `native`; SHA256 `68908be8d452ff657a0a3e16fe10544ac315742425a5aaf2b41f35ac87ab01ea`.
- CUDA jittor: 5/7 passed, 1 skipped, 1 failed; `57a8ac6af41ff5693435e4735bee36487a78eab6`; SHA256 `9087d7486f1b53242f19f02d88094dbe423322a3889bfd82c0bfc560d59cec5d`.
- CUDA torch: 6/7 passed, 1 skipped, 0 failed; `native`; SHA256 `38816e19f5a65517dff15ed9c02da3cb9aa0634630855a20066a40ff7e6ebf4c`.
- `tests/test_utils.py::UtilsTester::test_convert_to_fp32`: [torch.compile(fullgraph=True) is not implemented](https://github.com/Jittor/jittor/blob/57a8ac6af41ff5693435e4735bee36487a78eab6/compat/torch/installers/compiler.py)

Earlier results (excluded from current status):

- CUDA jittor: 5/7 passed, 1 skipped, 1 failed; `48f3e726726495df99b4f7e7f9e39869206ed3e7`; SHA256 `d4971301c85497388a8401f540f67b1118826d798093dd3e5ac607bd2c29d8b2`.
- CUDA torch: 6/7 passed, 1 skipped, 0 failed; `native`; SHA256 `38816e19f5a65517dff15ed9c02da3cb9aa0634630855a20066a40ff7e6ebf4c`.
- CPU jittor: 6/7 passed, 0 skipped, 1 failed; `48f3e726726495df99b4f7e7f9e39869206ed3e7`; SHA256 `d45d816652a4c38499a2bc6da032a81c5e50fb9e41eaed058ba8eb151c943826`.
- CPU torch: 7/7 passed, 0 skipped, 0 failed; `native`; SHA256 `68908be8d452ff657a0a3e16fe10544ac315742425a5aaf2b41f35ac87ab01ea`.
- `tests/test_utils.py::UtilsTester::test_convert_to_fp32`: [torch.compile(fullgraph=True) is not implemented](https://github.com/Jittor/jittor/blob/48f3e726726495df99b4f7e7f9e39869206ed3e7/compat/torch/installers/compiler.py)
