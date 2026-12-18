# ADAPTIVE STT ENGINE v7.0 — Absolute Industrial Local Speech & Auditory Cortex

[![Version](https://img.shields.io/badge/version-7.0.0-0ea5e9?style=for-the-badge)](https://github.com/juan3861/Adaptive-STT-Engine)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)](LICENSE)
[![APIs](https://img.shields.io/badge/Drop--In-OpenAI%20%7C%20Deepgram%20%7C%20WebRTC-8b5cf6?style=for-the-badge)](#-como-conectar-a-outros-projetos-5-formas-prontas)
[![PT-BR FLEURS](https://img.shields.io/badge/FLEURS%20PT--BR%20(100%20clips)-7.92%25%20WER-f59e0b?style=for-the-badge)](#-benchmarks-emp%C3%ADricos-auditados-v70)
[![CI](https://github.com/juan3861/Adaptive-STT-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/juan3861/Adaptive-STT-Engine/actions/workflows/ci.yml)

> **Um motor local completo de percepção auditiva e reconhecimento de fala (Speech-to-Text) 100% offline, projetado em padrão industrial para Português do Brasil (PT-BR) — com cancelamento de eco C++ WebRTC AEC3, limpeza neural em tempo real, biometria vocal dupla ("Só a Minha Voz"), diarização streaming de 4 locutores + overlap, fim de turno prosódico + semântico, comitê multi-arquitetura CPU+GPU com isolamento de falha e compatibilidade *drop-in* com OpenAI Whisper, Deepgram Streaming e WebRTC.**

---

## Sumário

- [O que é este projeto? (Explicação para qualquer pessoa)](#-o-que-é-este-projeto-explicação-para-qualquer-pessoa)
- [STT Comum vs. Adaptive STT Engine v7.0](#-stt-comum-vs-adaptive-stt-engine-v70)
- [Arquitetura Completa de Ponta a Ponta](#-arquitetura-completa-de-ponta-a-ponta)
- [Os 8 Pilares Arquiteturais v7.0](#-os-8-pilares-arquiteturais-v70)
- [Benchmarks Empíricos Auditados (v7.0)](#-benchmarks-empíricos-auditados-v70)
- [Como Conectar a Outros Projetos (5 Formas Prontas)](#-como-conectar-a-outros-projetos-5-formas-prontas)
- [Mapa Completo das Rotas da API (20 Endpoints)](#-mapa-completo-das-rotas-da-api-20-endpoints)
- [Instalação, Modelos e Operação 24/7](#-instalação-modelos-e-operação-247)
- [Estrutura Completa do Repositório](#-estrutura-completa-do-repositório)
- [Transparência Técnica & Limitações Conhecidas](#-transparência-técnica--limitações-conhecidas)

---

## O que é este projeto? (Explicação para qualquer pessoa)

**STT** significa *Speech-to-Text* — transformar fala humana em texto.

Um reconhecedor de voz comum recebe áudio e tenta adivinhar palavras às cegas. Quando há ventilador, TV ligada, eco das caixas de som ou simplesmente silêncio na sala, um STT comum erra palavras importantes ou **inventa frases que ninguém falou** (*"E aí?"*, *"Obrigado"*, *"Legenda por..."*).

O **ADAPTIVE STT ENGINE v7.0** resolve isso atuando como um **córtex auditivo completo rodando 100% no seu próprio computador** (zero nuvem, zero custo por minuto, privacidade total):

1. **Limpa o áudio antes de transcrever:** cancela o eco do próprio computador (`WebRTC AEC3`), limpa ruído ao vivo quadro a quadro (`Online GTCRN`), avalia a qualidade perceptual do som (`Microsoft DNSMOS P.835`) e isola a voz alvo até quando outra pessoa fala no mesmo volume (`VoxLock 0 dB`).
2. **Só acorda quando há voz humana real:** combina dois detectores de voz C++/ONNX (`TEN-VAD + Silero v5`), um portão físico de 5 sinais acústicos, classificador de eventos (`Zipformer`) e medidor de distância para eliminar alucinações no silêncio.
3. **Sabe exatamente quem está falando:** opera no modo **"Só a Minha Voz"** (bloqueando TV e outras pessoas via biometria vocal dupla `TitaNet + ReDimNet-B2`) ou identifica **até 4 pessoas ao vivo** (`NVIDIA Streaming Sortformer v2.1`), avisando quando falam por cima uma da outra.
4. **Legenda ao vivo e respeita seu ritmo de fala:** escreve a cada `160 ms` (`Nemotron 3.5`) e decide quando você terminou a frase cruzando **entonação** (`Smart Turn v3.2`) + **sentido semântico em Português** (`LiveKit Turn Detector Q8`).
5. **Cruza múltiplos cérebros de IA e se auto-cura:** combina **Parakeet-TDT-0.6B PT-BR** na CPU com **Whisper Large-v3-Turbo Q8** na GPU Vulkan (em processo isolado com Circuit Breaker), **Distil-Whisper PT-BR** como 3º juiz de desempate e **Qwen3-1.7B** como árbitro restrito. Se a GPU travar, o sistema cai para CPU em `0,01 ms` e se recupera sozinho sem derrubar nenhum cliente.

> Quer o guia completo em linguagem 100% acessível? Veja também [`docs/GUIA_COMPLETO_PROJETO.md`](docs/GUIA_COMPLETO_PROJETO.md).

### Dashboard v7.0 (captura real do sistema rodando)

![Dashboard Adaptive STT Engine v7.0](docs/assets/dashboard_v7.png)

*Painel web em `http://127.0.0.1:8096/`: compara "Sem Sistema (Whisper puro)" vs "Com Sistema (Adaptive STT v7.0)" lado a lado, com controles de Só Minha Voz (TitaNet + ReDimNet), Online GTCRN, Diarização Sortformer 4-Spk, VoxLock 0 dB, 3º Juiz Distil-Whisper, WebRTC AEC3 e seleção de transporte (PCM16 / Opus / WebRTC).*

---

## STT Comum vs. Adaptive STT Engine v7.0

| Problema no Mundo Real | STT Comum (Whisper puro) | Adaptive STT Engine v7.0 |
| :--- | :--- | :--- |
| **Silêncio / Ventilador** | Alucina *"E aí?"*, *"Obrigado"*, *"Legenda..."* | **Dual-VAD + Capture Gate 5 sinais + SED Zipformer** bloqueiam silêncio e ruído antes do ASR |
| **TV ligada ou outra pessoa na sala** | Transcreve tudo misturado | **Biometria Dual (`TitaNet` + `ReDimNet-B2`, `FAR 0%`)** + **VoxLock `0 dB`** ouvem só o dono |
| **Eco da própria IA falando (Barge-In)** | A IA ouve a própria voz e entra em loop | **C++ WebRTC AEC3 (`10 ms`) + WASAPI Loopback + FFT Delay Lock** (`63,48 dB` ERLE) |
| **Pausa no meio da frase** | Corta a fala pela metade | **Dual-EOT (`Smart Turn v3.2` prosódico + `LiveKit Q8` semântico PT-BR)** |
| **Reunião com várias pessoas** | Texto único sem saber quem falou | **Streaming Sortformer v2.1** (4 locutores + overlap ao vivo) + **PyAnnote 3.0** word-level |
| **Crash/TDR na placa de vídeo** | Derruba o servidor inteiro | **Subprocesso GPU isolado + Circuit Breaker (`CLOSED/OPEN/HALF_OPEN`) + auto-cura** |
| **Uso em rede/internet (WAN)** | PCM bruto pesado (~256 kbps) sem tolerância a perdas | **Opus RFC 6716 (`~13,6×` menor) + Packet Loss Concealment (PLC) + WebRTC DTLS-SRTP + TLS/WSS** |
| **Integração com outros apps** | Precisa criar cliente proprietário | **Drop-in OpenAI (`/v1/audio/transcriptions`), Deepgram (`/v1/listen`), WebRTC, SDK Python e CLI** |

---

## Arquitetura Completa de Ponta a Ponta

```mermaid
flowchart LR
    In["Entrada\nHTTP / WS PCM16 / WS Opus+PLC / WebRTC DTLS-SRTP"] --> Dec["Zero-Copy RAM\nPyAV + Opus PLC"]
    WASAPI["WASAPI Loopback\nÁudio do Sistema"] --> AEC["WebRTC AEC3 10ms\nFFT Delay Lock + AECMOS"]
    Dec --> AEC
    AEC --> OGT["Online GTCRN\nDenoiser Causal"]
    OGT --> Gate["Porteiro Inteligente\nTEN-VAD + Silero v5 + Capture Gate + DNSMOS P.835 + SED"]
    Gate --> SF["Streaming Sortformer v2.1\n4 Locutores + Overlap"]
    Gate --> Nem["Nemotron 3.5 Streaming\nO(N) 160ms (TTFT 114ms)"]
    Gate --> EOT["Dual-EOT\nSmart Turn v3.2 + LiveKit Q8 PT-BR"]
    EOT --> Bio["Biometria Dual + Separação\nTitaNet + ReDimNet-B2 / DPDFNet4 / VoxLock 0dB"]
    Bio --> PK["Parakeet TDT 0.6B PT-BR\nCPU AVX2 + Hotwords + C++ Micro-Batch"]
    Bio --> GPU["Worker GPU Isolado (SharedMem)\nWhisper Large-v3-Turbo Q8 Vulkan + Circuit Breaker"]
    PK --> MBR["Fusão MBR + 3º Juiz Distil-PTBR\n+ Árbitro Qwen3-1.7B + Memória de Erros"]
    GPU --> MBR
    MBR --> Out["Saída Unificada\nNativo / OpenAI v1 / Deepgram v1 / WebRTC DC / Prometheus"]
```

---

## Os 8 Pilares Arquiteturais v7.0

1. **Streaming Diarization 4-Locutores + Overlap em Tempo Real** ([`acoustic/streaming_sortformer.py`](acoustic/streaming_sortformer.py))
   - `NVIDIA Streaming Sortformer v2.1 ONNX` com extrator NeMo 128-mel em NumPy/SciPy puro e cache AOSC (`spkcache` / `fifo`), detectando até 4 falantes simultâneos e sobreposição (`overlap_detected`) ao vivo e vinculando automaticamente o slot biométrico do dono (`has_owner_bound`).
2. **Detecção de Fim de Turno Dual-Modalidade (Prosódico + Semântico PT-BR)** ([`acoustic/turn_detector.py`](acoustic/turn_detector.py), [`acoustic/semantic_turn_detector.py`](acoustic/semantic_turn_detector.py))
   - Execução concorrente (`asyncio.gather`) entre **Pipecat Smart Turn v3.2 INT8** (prosódia/entonação) e **LiveKit Multilingual Turn Detector Q8** (`tokenizers` + limiar PT-BR `0.0069`) tanto em WebSocket quanto em WebRTC.
3. **Biometria Vocal Dual-Arquitetura + Telemetria Perceptual DNSMOS P.835 & AECMOS** ([`acoustic/denoiser.py`](acoustic/denoiser.py), [`acoustic/quality_mos.py`](acoustic/quality_mos.py))
   - Fusão de **NeMo TitaNet-Small 192-D** + **ReDimNet-B2 VoxCeleb2 192-D** com auto-bootstrap a partir da amostra matriculada (`FAR = 0,0%` / `FRR = 0,0%`).
   - **Microsoft DNSMOS P.835** (`SIG / BAK / OVR`) governa dinamicamente o acionamento do denoiser pesado **DPDFNet4** (`bak < 2.35 or ovr < 2.15`), evitando degradar fala limpa; **Microsoft AECMOS** mede eco residual e degradação vocal.
4. **Online GTCRN + True `O(N)` `160 ms` Streaming em RAM Zero-Copy** ([`recognition/streaming_nemotron.py`](recognition/streaming_nemotron.py), [`api/server.py`](api/server.py))
   - `sherpa_onnx.OnlineSpeechDenoiser (GTCRN)` causal acoplado ao **NVIDIA Nemotron-3.5-ASR-Streaming-0.6B-160ms INT8** (`TTFT = 114,34 ms`, mediana `117,67 ms`/passo) sem escrita de arquivos temporários em disco (`persist_artifacts=False`).
5. **Parakeet C++ Micro-Batching + Comitê Tri-Arquitetura PT-BR + Árbitro LLM** ([`recognition/parakeet_ptbr.py`](recognition/parakeet_ptbr.py), [`intelligence/consensus.py`](intelligence/consensus.py), [`intelligence/arbiter_llm.py`](intelligence/arbiter_llm.py))
   - Worker dedicado com `rec.decode_streams(streams)` (coalescência até 4 streams sob rajadas concorrentes), *hotword boosting* SentencePiece zero-reload, `ys_log_probs` reais, fusão MBR com Whisper Safe DynCtx anti-loop, 3º juiz **Distil-Whisper PT-BR** sob demanda e árbitro restrito **Qwen3-1.7B-Q4_K_M**.
6. **Isolamento de GPU Vulkan em Subprocesso + Circuit Breaker Auto-Curativo** ([`recognition/whisper_gpu_worker.py`](recognition/whisper_gpu_worker.py))
   - `whisper.dll` (`ggml-vulkan.dll`) executa em processo filho `spawn` via `multiprocessing.shared_memory`. Qualquer exceção nativa, timeout ou TDR abre o disjuntor (`OPEN`), libera VRAM imediatamente, desvia para CPU em `0,01 ms` e sonda recuperação automática (`HALF_OPEN → CLOSED`).
7. **Prontidão WAN: Opus PLC + WebRTC DTLS-SRTP STUN/TURN + TLS/WSS** ([`audio/opus_codec.py`](audio/opus_codec.py), [`api/webrtc_transport.py`](api/webrtc_transport.py), [`cli.py`](cli.py))
   - Compressão Opus RFC 6716 (`13,04×–13,67×` menos banda) com `OpusFrameDecoder.decode_plc()` (sem envenenar o contexto Libav/PyAV em EOF), suporte a `ADAPTIVE_STT_ICE_SERVERS` para STUN/TURN, `ADAPTIVE_STT_API_KEY` e `--ssl-certfile`/`--ssl-keyfile`.
8. **Operação 24/7 Persistente, Dashboard v7.0 & Observabilidade Prometheus** ([`scripts/install_windows_service.ps1`](scripts/install_windows_service.ps1), [`dashboard/index.html`](dashboard/index.html))
   - Tarefas persistentes Windows headless em prioridade `Normal` (`<Priority>4</Priority>`), pré-aquecimento ONNX no boot, logs rotativos (`20 MB × 5`), painel plugável em `:8096` e métricas `/metrics` + `/metrics/prometheus`.

---

## Benchmarks Empíricos Auditados (v7.0)

> Hardware de referência testado: **Intel Xeon E5-2697 v3 (14c/28t AVX2, 32 GB RAM) + AMD Radeon RX 580 8 GB Vulkan**. Todos os relatórios brutos estão versionados em [`benchmarks/`](benchmarks/).

### 1. Precisão & Velocidade Multi-Domínio PT-BR ([`v7_golden_100_ptbr_report.json`](benchmarks/v7_golden_100_ptbr_report.json))

| Modo de Inferência | Google FLEURS PT-BR (`100` clipes / `2.552` palavras) | RULER PT-BR Comandos (`35` clipes / `204` palavras) | RTF Mediano (FLEURS) | Latência p50 (FLEURS / RULER) |
| :--- | :---: | :---: | :---: | :---: |
| **`ultra_fast`** *(Parakeet + Hotwords + DNSMOS)* | **WER `8,70%`** · CER `5,35%` | **WER `4,90%`** | **`0,1524`** *(6,56× RT)* | `2015 ms` / **`557 ms`** |
| **`superhuman_dual`** *(Parakeet + Whisper RX 580 + Distil + Qwen3)* | **WER `7,92%`** *(-0,78 p.p.)* · **CER `4,75%`** | WER `6,37%` | `0,3980` *(2,51× RT)* | `5744 ms` / `1054 ms` |

### 2. Auditoria de Caos, Transporte, Biometria & Eco ([`v7_brutal_ceiling_audit_report.json`](benchmarks/v7_brutal_ceiling_audit_report.json), [`v6_world_ceiling_audit_report.json`](benchmarks/v6_world_ceiling_audit_report.json), [`v6_transport_aec_audit_report.json`](benchmarks/v6_transport_aec_audit_report.json))

| Dimensão Auditada | Evidência Empírica Medida | Status |
| :--- | :--- | :---: |
| **Estresse Caótico 8 Clientes + GPU Crash & Self-Heal** | `2` HTTP Ogg/Opus + `2` WS Opus com **`10%` de perda PLC (`9` frames recuperados/stream)** + `2` Deepgram PCM + `2` WebRTC DTLS-SRTP + **queda forçada RX 580 (`OPEN`) → auto-cura (`CLOSED`)** · `0` erros · `0` leaks | **PROVADO** |
| **Streaming Sortformer v2.1 + Online GTCRN (`0 dB` Overlap)** | `online_gtcrn_active = true`, `overlap_detected = true`, `labels = ["Mestre Ruan", "Speaker 1"]` | **PROVADO** |
| **Streaming `O(N)` `160 ms` (`/stream` & `/v1/listen`)** | **`TTFT = 114,34 ms`** · **`117,67 ms`/passo** (mediana) | **PROVADO** |
| **Biometria Vocal Dual (`TitaNet + ReDimNet-B2`)** | **`FAR = 0,0%` / `FRR = 0,0%`** (`TitaNet = 0,8056`, `ReDimNet = 0,7205`, externo bloqueado `0,1173`) | **PROVADO** |
| **DNSMOS P.835 Discriminação Limpo vs. Ruidoso** | Áudio limpo `OVR = 3,773` vs. ruidoso `OVR = 1,264` | **PROVADO** |
| **Compressão Opus RFC 6716** | **`13,04×`** (HTTP Ogg/Opus) · **`13,67×`** (WebSocket `20 ms`) | **PROVADO** |
| **WebRTC AEC3 `10 ms` C++ (Echo Cancellation)** | **`63,48 dB` ERLE** (eco direto de fala) · **`32,75 dB` ERLE** (atraso dinâmico `140 ms`) · **`18,55 dB` ERLE** (HIL WASAPI Loopback + mic real) | **PROVADO** |
| **Soak Test Misto (`182s`, 4 protocolos)** | `28` operações · `0` erros · `0` vazamentos disco/WS/WebRTC · GPU `CLOSED` | **PROVADO** |

---

## Como Conectar a Outros Projetos (5 Formas Prontas)

Com o servidor rodando em `http://127.0.0.1:8095`, qualquer aplicação (Python, Node.js, C#, Go, navegador, n8n, LangChain, agentes de voz) pode consumir o motor imediatamente:

### 1. Drop-In OpenAI Whisper API (Zero adaptação)
```python
import requests

with open("audio.mp3", "rb") as f:  # WAV, MP3, OGG, OPUS, WEBM, M4A
    r = requests.post(
        "http://127.0.0.1:8095/v1/audio/transcriptions",
        files={"file": ("audio.mp3", f, "audio/mpeg")},
        data={"model": "adaptive-stt-v7", "response_format": "verbose_json"},
    )
print(r.json()["text"])
```

```bash
curl -X POST http://127.0.0.1:8095/v1/audio/transcriptions \
  -F "file=@audio.wav" \
  -F "model=adaptive-stt-v7"
```

### 2. Drop-In Deepgram Real-Time Streaming (WebSocket)
Aponte qualquer cliente Deepgram para:
- `ws://127.0.0.1:8095/v1/listen` *(PCM16 16 kHz mono)*
- `ws://127.0.0.1:8095/v1/listen?encoding=opus&sample_rate=48000` *(Opus 20 ms comprimido ~13× menor)*

### 3. SDK Python Oficial (`AdaptiveSTTPluginClient`)
Importe [`integration/voice_runtime_plugin.py`](integration/voice_runtime_plugin.py) em qualquer projeto Python:

```python
import sys
sys.path.insert(0, r"F:\ADAPTIVE_STT_ENGINE")
from integration.voice_runtime_plugin import AdaptiveSTTPluginClient

stt = AdaptiveSTTPluginClient(
    base_url="http://127.0.0.1:8095",
    only_target_voice=True,           # Biometria Dual: ouve apenas o dono
    inference_mode="superhuman_dual", # ou "ultra_fast" para comandos curtos
    diarize=True,                     # Separa locutores
    online_denoise=True,              # Online GTCRN no streaming
)

res = stt.transcribe_file("reuniao.wav")
print("Texto:", res["text"])
print("Locutores:", res["speaker_turns"])
```

O SDK também expõe `await stt.stream_pcm_chunks(...)`, `await stt.stream_opus_chunks(...)`, `stt.record_feedback(...)`, `stt.toggle_aec(True)` e `stt.interrupt_tts_daemon()` (para *barge-in*).

### 4. WebSocket Nativo & WebRTC DTLS-SRTP (Navegadores / WAN)
- **WebSocket nativo:** `ws://127.0.0.1:8095/stream?mode=ultra_fast&only_me=1&diarize=1&online_denoise=1&encoding=opus&sample_rate=48000`
- **WebRTC RTP + DataChannel:** envie o SDP *offer* para `POST http://127.0.0.1:8095/v1/webrtc/offer` e receba `partial_stable` e `final` no DataChannel JSON (exemplo completo pronto no [`dashboard/index.html`](dashboard/index.html)).

### 5. Linha de Comando (CLI)
```powershell
# Transcrever arquivo direto no terminal
.\adaptive_stt.cmd transcribe "audio.wav"

# Matricular biometria vocal (TitaNet + ReDimNet + VoxLock)
.\adaptive_stt.cmd enroll-voice "C:\caminho\amostras_da_minha_voz"

# Ensinar correção permanente na memória SQLite
.\adaptive_stt.cmd feedback "eter mind" "AetherMind"
```

---

## Mapa Completo das Rotas da API (20 Endpoints)

| Método | Rota | Descrição |
| :---: | :--- | :--- |
| `POST` | `/transcribe` | Upload multipart de áudio (WAV/MP3/OGG/Opus/WebM/M4A) com saída rica (`VerifiedTranscriptResult`). |
| `POST` | `/transcribe/path` | Transcreve arquivo local em disco sem tráfego HTTP de payload. |
| `POST` | `/v1/audio/transcriptions` | Compatível *drop-in* com OpenAI Whisper API (`json`, `text`, `verbose_json`). |
| `POST` | `/compare` | Comparação lado a lado Whisper puro vs. Adaptive STT Engine v7.0. |
| `WS` | `/stream` | Streaming `O(N)` `160 ms` nativo (PCM16 ou Opus+PLC, Sortformer v2.1, Online GTCRN, Dual-EOT). |
| `WS` | `/v1/listen` | Streaming compatível *drop-in* com Deepgram. |
| `POST` | `/v1/webrtc/offer` | Sinalização SDP WebRTC DTLS-SRTP Opus + DataChannel JSON. |
| `GET` / `DELETE` | `/v1/webrtc/sessions` / `/{session_id}` | Listagem e encerramento determinístico de sessões WebRTC. |
| `POST` | `/enroll-voice` | Matrícula biométrica do locutor alvo (TitaNet 192-D + ReDimNet-B2 192-D + VoxLock). |
| `POST` | `/vocabulary` | Adiciona termos prioritários (*hotwords*) para reforço dinâmico zero-reload. |
| `POST` | `/feedback` | Registra correção validada na memória persistente SQLite. |
| `POST` | `/calibrate-noise-floor` | Calibra o piso de ruído ambiente da sala. |
| `POST` | `/aec/toggle` | Liga/desliga o cancelamento de eco ao vivo via WASAPI Loopback. |
| `GET` | `/health` | Saúde instantânea do motor, flags v7.0 e estado do Circuit Breaker da GPU. |
| `GET` | `/capabilities` | Lista completa de modelos e capacidades ativas. |
| `GET` | `/metrics` | Telemetria JSON (latências p50/p95/p99, batching, GPU trips/heals, sessões, RAM). |
| `GET` | `/metrics/prometheus` | Métricas em formato OpenMetrics / Prometheus. |
| `POST` | `/internal/chaos/trip-gpu` / `heal-gpu` | Ganchos determinísticos de Chaos Engineering para testar queda e auto-cura da GPU. |

---

## Instalação, Modelos e Operação 24/7

### 1. Instalar dependências Python
```bash
git clone https://github.com/juan3861/Adaptive-STT-Engine.git
cd Adaptive-STT-Engine
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configurar modelos locais
Baixe/posicione os pesos ONNX/GGUF conforme o guia detalhado em **[`docs/MODEL_SETUP.md`](docs/MODEL_SETUP.md)** (o sistema degrada graciosamente caso algum modelo opcional não esteja presente).

### 3. Executar localmente (desenvolvimento) ou 24/7 (produção Windows)
```powershell
# Desenvolvimento (HTTP + WS em :8095)
python cli.py serve --host 127.0.0.1 --port 8095

# Com HTTPS / WSS nativo (WAN)
python cli.py serve --host 0.0.0.0 --port 8443 --ssl-certfile cert.pem --ssl-keyfile key.pem

# Dashboard plugável em :8096
python dashboard/run_dashboard.py

# Produção 24/7 no Windows (Task Scheduler headless em Priority 4 / Normal)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/install_windows_service.ps1
```

Configure variáveis opcionais de segurança/WAN a partir de [`.env.example`](.env.example) (`ADAPTIVE_STT_API_KEY`, `ADAPTIVE_STT_CORS_ORIGINS`, `ADAPTIVE_STT_ICE_SERVERS`, `ADAPTIVE_STT_MAX_WS`, `ADAPTIVE_STT_MAX_TURN_SEC`).

---

## Estrutura Completa do Repositório

```text
Adaptive-STT-Engine/
├── acoustic/               # AEC3 10ms, WASAPI Loopback, Online GTCRN, DPDFNet4, VoxLock,
│                           # TitaNet + ReDimNet-B2, DNSMOS + AECMOS, Dual-VAD, Sortformer v2.1,
│                           # PyAnnote 3.0, Smart Turn v3.2 + LiveKit Q8 PT-BR, SED Zipformer
├── api/                    # FastAPI server.py (20 rotas) & WebRTC DTLS-SRTP (webrtc_transport.py)
├── audio/                  # Zero-Copy ingestion.py & Opus RFC 6716 + PLC (opus_codec.py)
├── benchmarks/             # Golden PT-BR (FLEURS + RULER), Soak Test & relatórios JSON auditados
├── dashboard/              # Interface web plugável v7.0 (index.html, pcm-worklet.js, run_dashboard.py)
├── docs/                   # GUIA_COMPLETO_PROJETO.md (para leigos) & MODEL_SETUP.md
├── engine/                 # Maestro orchestrator.py, config.py & schemas.py
├── integration/            # SDK Python oficial (voice_runtime_plugin.py)
├── intelligence/           # Calibração, Fusão MBR, Supervisor, Qwen3 Arbiter & Guarda Lexical
├── learning/               # Extrator de contexto, vocabulário dinâmico & memória SQLite
├── recognition/            # Nemotron 3.5, Parakeet Micro-Batch, Whisper GPU Worker Isolado, Distil PT-BR
├── scripts/                # Supervisor 24/7 (serve_supervised.py) & instalador Windows Task Scheduler
├── tests/                  # Suítes unitárias (27 testes) e auditorias empíricas v2 → v7 Chaos
├── .github/workflows/      # CI automatizado (sintaxe, schemas & integridade JSON)
├── cli.py                  # Interface de linha de comando (serve, transcribe, enroll-voice, feedback)
├── pyproject.toml          # Metadados do pacote v7.0.0
├── requirements.txt        # Dependências Python
└── LICENSE                 # MIT License
```

---

## Transparência Técnica & Limitações Conhecidas

Seguindo engenharia de verdade radical, documentamos explicitamente os limites atuais observados em medição real:

1. **Pegada de RAM sob carga pesada:** com o conjunto completo de modelos quentes após longas baterias multi-modo, o processo da API ocupa entre **`~2,2 GB` e `~4,0 GB` de RAM** (há evicção automática por TTL para modelos pesados ociosos, mas executar vários servidores LLM grandes simultaneamente em hosts de 32 GB reduz a margem de commit virtual).
2. **Acoplamento acústico físico pelo ar (`caixa de som → ar → microfone`):** o WebRTC AEC3 está comprovado em eco direto (`63,48 dB` ERLE), atraso dinâmico (`32,75 dB` ERLE) e Hardware-in-the-Loop com loopback real WASAPI + ruído real de microfone (`18,55 dB` ERLE); o ensaio presencial com alto-falantes físicos em volume elevado vazando pelo ar diretamente para o microfone segue pendente de validação física.
3. **Trade-off `ultra_fast` vs. `superhuman_dual`:** em falas contínuas longas multi-falante (FLEURS `100` clipes), `superhuman_dual` reduz o WER em `-0,78 p.p.` (`8,70% → 7,92%`). Em comandos curtos limpos (RULER `35` clipes), `ultra_fast` apresentou menor WER (`4,90%` vs. `6,37%`) e metade da latência (`557 ms` vs. `1054 ms`).
4. **Caminhos de modelos externos:** o arquivo [`engine/config.py`](engine/config.py) traz caminhos padrão Windows (`C:\VoiceRuntime_Models`, `F:\data\models`) para uso imediato no ambiente original; em novos ambientes, ajuste via `EngineConfig(...)` conforme [`docs/MODEL_SETUP.md`](docs/MODEL_SETUP.md).

---

## Licença

Distribuído sob a licença **MIT**. Veja [`LICENSE`](LICENSE) para mais detalhes.
