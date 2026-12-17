# Benchmark Empírico A/B — ADAPTIVE STT ENGINE vs. Whisper Puro

- **Hardware:** `Radeon RX 580 Series (Vulkan0) + Intel Xeon E5-2697 v3 (AVX2)`
- **Modelo Base:** `ggml-large-v3-turbo-q8_0.bin`
- **WER Médio (Fala):** `18.18%` (Whisper Puro) → **`9.09%`** (Adaptive STT Engine)
- **Redução Relativa de WER:** **`50.0%`**
- **Falsas Inserções Totais:** `5` → **`0`**

| Cenário | Ambiente Detectado | SNR (dB) | WER Whisper Puro | WER Adaptive STT | RTF Whisper | RTF Adaptive | Decisão Supervisor |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Voz Limpa PT-BR | `clean` | 50.0 | 18.18% | **9.09%** | 0.82 | 0.829 | `accept_fast` |
| Ventilador ao Fundo | `fan_stationary` | 11.01 | 18.18% | **9.09%** | 0.7992 | 1.689 | `consensus_merged` |
| Televisão / Voz Secundária | `clean` | 50.0 | 18.18% | **9.09%** | 0.8027 | 0.8347 | `accept_fast` |
| Ruído / Cliques Digitais | `clean` | 32.75 | 18.18% | **9.09%** | 0.8044 | 0.8293 | `accept_fast` |
| Ambiente Sem Fala (Anti-Alucinação) | `silence` | 0.0 | 100.00% | **0.00%** | 0.9918 | 0.0175 | `reject_non_speech` |
