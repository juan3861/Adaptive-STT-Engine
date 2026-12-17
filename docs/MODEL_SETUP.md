# Guia de Modelos Locais & Binários (`MODEL_SETUP.md`)

Por boas práticas de engenharia (e limite de 100 MB do GitHub), **pesos neurais (`.onnx`, `.gguf`, `.bin`), DLLs compiladas (`bin/`) e biometria vocal pessoal (`learning_store/*.wav`, `*.npy`) não são versionados no Git**.

Todos os modelos são opcionais de forma graciosa (*graceful degradation*): o motor detecta automaticamente o que está disponível em disco no endpoint `GET /health` e ajusta o pipeline em tempo de execução.

---

## 1. Modelos Acústicos & Perceptivos (ONNX)

Os caminhos padrão estão definidos em [`engine/config.py`](../engine/config.py) e podem ser customizados instanciando `EngineConfig(...)`:

| Componente | Modelo | Caminho Padrão | Papel |
| :--- | :--- | :--- | :--- |
| **Dual-VAD (1)** | Silero VAD v5 | `models/silero_vad.onnx` | Detecção primária de segmentos de fala |
| **Dual-VAD (2)** | TEN-VAD | `models/ten-vad.onnx` | Detecção de voz de baixa latência C++/ONNX |
| **Online Denoiser** | GTCRN Simple | `models/gtcrn_simple.onnx` | Denoising causal quadro a quadro (`OnlineSpeechDenoiser`) |
| **Denoiser Pesado** | DPDFNet4 (fallback DPDFNet2) | `C:\VoiceRuntime_Models\denoiser\dpdfnet4.onnx` / `models/dpdfnet2.onnx` | Limpeza pesada acionada quando `DNSMOS` indica ruído real |
| **Target Extraction 0 dB** | Sherpa-ONNX VoxLock INT8 | `models/sherpa-onnx-voxlock-int8/` (`enroll.onnx`, `chunk_int8.onnx`) | Extração de voz alvo sob fala sobreposta no mesmo volume |
| **Sound Events (SED)** | Zipformer Audio Tagging | `models/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15/` | Classificação de fala vs teclado, alarme, telefone, ventilador |
| **Biometria (1)** | NVIDIA NeMo TitaNet-Small 192-D | `models/nemo_en_titanet_small.onnx` | Verificação de locutor primária |
| **Biometria (2)** | ReDimNet-B2 VoxCeleb2 192-D | `C:\VoiceRuntime_Models\sie\redimnet_b2_vox2.onnx` | Verificação ortogonal de locutor (Dual Biometrics) |
| **Diarização Streaming** | NVIDIA Streaming Sortformer v2.1 | `C:\VoiceRuntime_Models\sie\diar_streaming_sortformer_4spk-v2.1.onnx` | Diarização em tempo real 4 locutores + detecção de overlap |
| **Diarização Offline** | PyAnnote Segmentation 3.0 INT8 | `C:\VoiceRuntime_Models\sie\pyannote_seg3\model.int8.onnx` | Atribuição palavra por palavra no pós-processamento |
| **EOT Prosódico** | Pipecat Smart Turn v3.2 INT8 | `models/smart-turn-v3.2-cpu.onnx` | Detecção prosódica de fim de turno |
| **EOT Semântico PT-BR** | LiveKit Multilingual Turn Detector Q8 | `C:\VoiceRuntime_Models\eot\livekit_turn_detector/` (`model_q8.onnx`, `tokenizer.json`, `languages.json`) | Detecção semântica de completude de frase em PT-BR |
| **Qualidade Perceptual** | Microsoft DNSMOS P.835 | `C:\VoiceRuntime_Models\mos\sig_bak_ovr.onnx` | Scores `SIG`, `BAK` e `OVR` para gating adaptativo |
| **Qualidade de Eco** | Microsoft AECMOS | `C:\VoiceRuntime_Models\mos\aecmos_1668423760.onnx` | Avaliação de eco residual (`echo_mos`) e degradação (`deg_mos`) |

---

## 2. Motores de Reconhecimento de Fala (ASR) & Árbitro LLM

| Papel | Modelo / Binário | Caminho Padrão | Hardware Alvo |
| :--- | :--- | :--- | :--- |
| **Streaming O(N) 160ms** | NVIDIA Nemotron-3.5-ASR-Streaming-0.6B INT8 | `C:\VoiceRuntime_Models\stt\sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11` | CPU AVX2 (`sherpa-onnx`) |
| **Primário PT-BR (Fast + Batch)** | NVIDIA Parakeet-TDT-0.6B-v3-PTBR INT8 | `C:\VoiceRuntime_Models\stt\parakeet-tdt-0.6b-v3-ptBR-int8` | CPU AVX2 (`modified_beam_search` + `decode_streams`) |
| **Paralelo GPU (Dual)** | Whisper Large-v3-Turbo Q8 (`ggml-large-v3-turbo-q8_0.bin`) + `bin/whisper.dll` (`ggml-vulkan.dll`) | `F:\data\models\ggml-large-v3-turbo-q8_0.bin` & `bin/` | GPU Vulkan (ex.: Radeon RX 580) em processo filho isolado |
| **3º Juiz PT-BR (Lazy)** | Distil-Whisper Large-v3 PT-BR INT8 (`sherpa-onnx`) | `C:\VoiceRuntime_Models\stt\distil-whisper-large-v3-ptbr-sherpa` | CPU sob demanda (somente palavras divergentes) |
| **Fallback Ortogonal** | NeMo FastConformer Hybrid Large PT INT8 | `models/fastconformer_pt_int8/` | CPU fallback |
| **Árbitro LLM (Restrito)** | Qwen3-1.7B-Q4_K_M (`llama-server.exe`) | `C:\VoiceRuntime_Models\llm\Qwen3-1.7B-Q4_K_M.gguf` | CPU sob demanda (somente empates acústicos raros) |

---

## 3. Matrícula da Sua Própria Voz (Biometria + VoxLock)

Depois de instalar os modelos acima e iniciar o servidor, cadastre uma pasta com 2 a 5 gravações limpas da sua voz (`.wav`, 16 kHz ou qualquer taxa):

```powershell
# Via linha de comando
.\adaptive_stt.cmd enroll-voice "C:\caminho\minhas_gravacoes_de_voz"

# Ou via HTTP (servidor ativo em 8095)
curl -X POST http://127.0.0.1:8095/enroll-voice ^
  -H "Content-Type: application/json" ^
  -d "{\"file_path\": \"C:/caminho/minhas_gravacoes_de_voz\"}"
```

Isso gera automaticamente os arquivos locais (ignorados pelo `.gitignore`) em `learning_store/`:
- `target_voice_titanet_192d.npy`
- `target_voice_redimnet_192d.npy`
- `target_voice_signature.npy`
- `ruan_voxlock_enroll_16k.wav` (amostra de referência para extração 0 dB)
