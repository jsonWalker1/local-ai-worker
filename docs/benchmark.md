# Benchmark: Qwen 2.5 Coder 14B and Devstral 24B

Measured on 28 September 2026 over the whole path: Mac, network, worker, Ollama, model.

- **Task:** 10 questions about one private code base. Both models got the same questions and the same files.
- **Worker machine:** Ryzen 5 5600, AMD GPU with 12 GB of memory, 16 GB RAM, Ubuntu, Ollama 0.12.5
- **Settings:** Q4_K_M models, context window of 8,192 tokens

| | Qwen 14B | Devstral 24B |
|---|---:|---:|
| Answered on the first try | 10 of 10 | 5 of 10 |
| Answered after a worker restart | not needed | 10 of 10 |
| Average time per answer | 69.7 s | 179.5 s |
| Median time per answer | 73.0 s | 197.9 s |

Qwen fits in the GPU memory. Devstral does not, so part of it runs on the CPU.

## The failure

During a Devstral run the connection dropped after 83 seconds. The next four requests were refused, because nothing was listening on the worker port any more. After a manual restart the same tasks passed.

Low memory is a possible cause, but I did not collect the system logs, so it is not confirmed. The systemd unit now restarts the worker if it crashes. I have not repeated the test since.

## What this does not show

- Ten questions about one project is a small sample.
- Answers were checked only for made-up file and function names. None were found, but that does not prove the explanations were right.
- The benchmark ran before the error handling and secret-file changes in this version.

The questions and answers are not published, because they describe a private project.
