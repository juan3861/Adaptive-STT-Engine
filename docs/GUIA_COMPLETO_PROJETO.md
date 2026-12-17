# Guia Completo — ADAPTIVE STT ENGINE v7.0

> **Para quem caiu neste projeto agora:** este documento explica em linguagem direta o que é este projeto, para que serve, onde cada parte fica, como testar sem programar e como conectar este motor de voz em qualquer outro projeto.

---

## 1. O que é este projeto?

**STT** significa *Speech-to-Text* (transformar fala humana em texto).

Um STT comum apenas recebe áudio e tenta adivinhar palavras. Em ambientes reais — com ventilador, TV ligada, eco das caixas de som ou silêncio — um STT comum costuma errar palavras ou **alucinar frases que ninguém falou** (*"E aí?"*, *"Obrigado"*, *"Legenda por..."*).

O **ADAPTIVE STT ENGINE v7.0** é um **sistema auditivo completo 100% local (offline)** que roda no seu próprio computador (sem mandar áudio para a nuvem e sem custo por minuto de API). Ele funciona como um **estúdio + porteiro + biometria vocal + comitê de especialistas de IA**:

1. **Limpa o som:** remove ruído de fundo, cancela eco do próprio PC e separa sua voz até quando outra pessoa fala no mesmo volume (`0 dB`).
2. **Só acorda quando há voz humana real:** ignora silêncio, teclado, alarme e ruído de sala.
3. **Reconhece quem está falando:** pode operar no modo **"Só a Minha Voz"** (bloqueando vozes estranhas por biometria dupla) ou identificar **até 4 pessoas ao mesmo tempo**, inclusive detectando falas simultâneas (*overlap*).
4. **Legenda ao vivo enquanto você fala:** escreve a cada `160 ms` e entende **pelo tom de voz e pelo sentido da frase em Português** quando você terminou de falar, sem te cortar no meio do pensamento.
5. **Cruza múltiplos cérebros de IA:** combina modelos na CPU e na GPU para reduzir erros — e, se a placa de vídeo travar, desvia para a CPU em milissegundos e **se recupera sozinho** sem derrubar ninguém.

---

## 2. Para que serve na prática?

- **Dar "ouvidos" a assistentes de IA e agentes de voz** (como `Voice Runtime 1.0` e `AetherMind`), com suporte a interrupção natural (*barge-in*).
- **Ditado de alta precisão em Português do Brasil (PT-BR)** sem alucinações no silêncio e aprendendo vocabulário/nomes próprios.
- **Modo "Só a Minha Voz" (`only_target_voice=True`):** permite usar comandos de voz perto de TV, rádio ou outras pessoas sem disparos falsos.
- **Transcrição de reuniões, aulas e arquivos de áudio** (WAV, MP3, OGG, Opus, WebM, M4A) indicando quem falou cada trecho (`Mestre Ruan`, `Speaker 1`, etc.).
- **Substituto local e gratuito de APIs pagas** — compatível *drop-in* com **OpenAI Whisper API (`/v1/audio/transcriptions`)** e **Deepgram Streaming (`/v1/listen`)**.

---

## 3. Onde o projeto está e como testar agora (sem programar)

- **Pasta raiz do projeto:** `F:\ADAPTIVE_STT_ENGINE`
- **Painel Web visual (Dashboard v7.0):** `http://127.0.0.1:8096/`
  - Basta abrir no navegador para testar seu microfone ao vivo, comparar **"Sem Sistema (Whisper puro) vs Com Sistema (Adaptive STT v7.0)"**, ligar/desligar **Só Minha Voz**, **Online GTCRN**, **Diarização Sortformer**, **Opus** ou **WebRTC**.
- **Servidor da API (onde outros apps se conectam):** `http://127.0.0.1:8095`
  - Saúde do sistema: `http://127.0.0.1:8095/health`
  - Métricas em tempo real: `http://127.0.0.1:8095/metrics`
  - Prometheus: `http://127.0.0.1:8095/metrics/prometheus`

### Serviços 24/7 no Windows
O projeto roda automaticamente em segundo plano (sem janelas abertas) por meio de duas tarefas agendadas do Windows com prioridade `Normal` (`<Priority>4</Priority>`):
- `AdaptiveSTT_API_8095` → executa `F:\ADAPTIVE_STT_ENGINE\scripts\serve_supervised.py` (logs rotativos em `F:\ADAPTIVE_STT_ENGINE\logs\api_8095.log` e `api_8095_uvicorn.log`)
- `AdaptiveSTT_Dashboard_8096` → executa `F:\ADAPTIVE_STT_ENGINE\dashboard\run_dashboard.py`

Comandos para gerenciar os serviços no PowerShell:
```powershell
# Instalar ou reiniciar tudo de forma limpa
powershell -NoProfile -ExecutionPolicy Bypass -File F:\ADAPTIVE_STT_ENGINE\scripts\install_windows_service.ps1

# Verificar se estão rodando
Get-ScheduledTask -TaskName "AdaptiveSTT_*" | Select-Object TaskName, State

# Desinstalar os serviços persistentes
powershell -NoProfile -ExecutionPolicy Bypass -File F:\ADAPTIVE_STT_ENGINE\scripts\uninstall_windows_service.ps1
```

---

## 4. Mapa de Pastas e Arquivos

| Pasta / Arquivo | Papel dentro do sistema |
| :--- | :--- |
| `acoustic/` | **Filtros acústicos e percepção:** cancelamento de eco C++ WebRTC AEC3 (`aec_loopback.py`, `live_loopback.py`), denoiser online/offline GTCRN + DPDFNet4 + VoxLock + biometria TitaNet/ReDimNet (`denoiser.py`), Dual-VAD Silero + TEN-VAD (`vad.py`), Capture Gate de 5 sinais (`capture_gate.py`), medidor de distância/zona (`distance_meter.py`), qualidade perceptual DNSMOS P.835 + AECMOS (`quality_mos.py`), eventos sonoros Zipformer (`sound_events.py`), diarização ao vivo Sortformer v2.1 (`streaming_sortformer.py`), diarização offline PyAnnote 3.0 (`diarizer.py`) e fim de turno prosódico + semântico (`turn_detector.py`, `semantic_turn_detector.py`). |
| `recognition/` | **Motores de reconhecimento de fala:** Nemotron 3.5 Streaming 160ms (`streaming_nemotron.py`), Parakeet-TDT-0.6B PT-BR com hotwords e micro-batching C++ (`parakeet_ptbr.py`), Whisper Large-v3-Turbo Q8 na GPU RX 580 isolado em subprocesso com Circuit Breaker (`whisper_gpu_worker.py`, `whisper_native.py`), 3º juiz Distil-Whisper PT-BR (`distil_whisper_ptbr.py`) e FastConformer ortogonal (`sherpa_adapter.py`). |
| `intelligence/` | **Supervisão e decisão:** calibração de confiança por palavra (`confidence.py`), fusão MBR entre motores (`consensus.py`), regras de reprocessamento (`supervisor.py`), árbitro LLM restrito Qwen3-1.7B (`arbiter_llm.py`), revisão de ditado (`dictation_rework.py`) e guarda lexical PT-BR (`lexical_guard.py`). |
| `engine/` | **Maestro central:** `orchestrator.py` (pipeline completo `AdaptiveSTTEngine`), `config.py` (caminhos de modelos e limiares) e `schemas.py` (estruturas JSON Pydantic). |
| `api/` | **Interfaces de rede:** `server.py` (FastAPI HTTP + WebSockets `/stream` e `/v1/listen` + compatibilidade OpenAI/Deepgram) e `webrtc_transport.py` (WebRTC DTLS-SRTP com STUN/TURN via `aiortc`). |
| `audio/` | **Entrada Zero-Copy e Opus:** `ingestion.py` (decodificação universal in-RAM) e `opus_codec.py` (Opus 20ms RFC 6716 + recuperação de pacotes perdidos `decode_plc()`). |
| `dashboard/` | **Interface web plugável v7.0:** `index.html`, `pcm-worklet.js` e `run_dashboard.py` (porta `8096`). |
| `integration/` | **SDK Python oficial:** `voice_runtime_plugin.py` (`AdaptiveSTTPluginClient`) pronto para importar em qualquer outro projeto Python. |
| `learning/` e `learning_store/` | **Personalização e memória persistente:** voz matriculada do dono (`target_voice_titanet_192d.npy`, `target_voice_redimnet_192d.npy`, `ruan_voxlock_enroll_16k.wav`), vocabulário customizado (`custom_vocabulary.json`) e banco SQLite de correções aprendidas (`error_memory.sqlite3`). |
| `models/` e `bin/` | **Modelos ONNX locais e binários C++/Vulkan** (`whisper.dll`, `ggml-vulkan.dll`, Silero, TEN-VAD, Smart Turn, GTCRN, DPDFNet, TitaNet, VoxLock, Zipformer). Modelos maiores compartilhados ficam em `C:\VoiceRuntime_Models` e `F:\data\models`. |
| `scripts/` | **Operação 24/7:** instalação/desinstalação de tarefas Windows e supervisor auto-recuperável (`serve_supervised.py`). |
| `tests/` e `benchmarks/` | **Auditoria e provas empíricas:** suítes automatizadas v2–v7 (`test_v7_brutal_ceiling_audit.py`), benchmark multi-domínio (`golden_ptbr_benchmark.py`) e relatórios JSON salvos. |

---

## 5. Como funciona por dentro (da voz ao texto)

```mermaid
flowchart LR
    In["Microfone / Arquivo / Rede\n(HTTP | WS PCM16 | WS Opus+PLC | WebRTC)"] --> Clean["1. Faxina Acústica\n(WebRTC AEC3 + Online GTCRN + DNSMOS + DPDFNet4/VoxLock)"]
    Clean --> Gate["2. Porteiro Anti-Alucinação\n(TEN-VAD + Silero v5 + Capture Gate + Distância + SED)"]
    Gate --> Who["3. Identidade & Locutores\n(Biometria TitaNet+ReDimNet / Sortformer 4-Locutores)"]
    Who --> Live["4. Streaming Ao Vivo 160ms\n(Nemotron 3.5 + Dual EOT SmartTurn+LiveKit PT-BR)"]
    Live --> Final["5. Comitê Final\n(Parakeet CPU + Whisper RX 580 Isolado + Distil + Qwen3)"]
    Final --> Out["6. Texto Verificado + Palavras + Confiança + Locutor"]
```

### Modos de inferência disponíveis
- **`ultra_fast` (rápido — recomendado para comandos curtos e resposta imediata):** usa `Parakeet-TDT-0.6B PT-BR` com *hotwords* e micro-batching C++ (`decode_streams`).
- **`superhuman_dual` (precisão máxima — recomendado para falas longas, ditado e reuniões):** roda `Parakeet` (CPU) e `Whisper Large-v3-Turbo Q8` (GPU RX 580 isolada) em paralelo → funde por MBR → aciona 3º juiz `Distil-Whisper PT-BR` em divergências → aciona árbitro `Qwen3-1.7B` nos casos mais ambíguos.

---

## 6. Como conectar a OUTROS projetos (5 formas prontas)

### Forma 1 — Compatível com OpenAI Whisper API (mais fácil)
Qualquer biblioteca, app ou ferramenta no-code (como n8n, LangChain, OpenAI SDK) que já suporte a API da OpenAI basta apontar para `http://127.0.0.1:8095/v1`:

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

### Forma 2 — Streaming em tempo real estilo Deepgram
Qualquer cliente compatível com Deepgram WebSocket pode conectar diretamente em:
- `ws://127.0.0.1:8095/v1/listen` (PCM16 16 kHz mono)
- `ws://127.0.0.1:8095/v1/listen?encoding=opus&sample_rate=48000` (Opus 20 ms comprimido ~13× menor)

### Forma 3 — SDK Python oficial (`AdaptiveSTTPluginClient`)
Para outros projetos Python, importe diretamente `F:\ADAPTIVE_STT_ENGINE\integration\voice_runtime_plugin.py`:

```python
import sys
sys.path.insert(0, r"F:\ADAPTIVE_STT_ENGINE")
from integration.voice_runtime_plugin import AdaptiveSTTPluginClient

stt = AdaptiveSTTPluginClient(
    base_url="http://127.0.0.1:8095",
    only_target_voice=True,           # ouve apenas a voz matriculada
    inference_mode="superhuman_dual", # ou "ultra_fast"
    diarize=True,                     # separa locutores
    online_denoise=True,              # Online GTCRN no streaming
)

res = stt.transcribe_file(r"F:\ADAPTIVE_STT_ENGINE\audio_samples\ruan_plugin_test_6s.wav")
print("Texto:", res["text"])
print("Locutores:", res["speaker_turns"])
```

O SDK também oferece `await stt.stream_pcm_chunks(...)`, `await stt.stream_opus_chunks(...)`, `stt.record_feedback(...)`, `stt.toggle_aec(True)` e `stt.interrupt_tts_daemon()` (para *barge-in*).

### Forma 4 — API HTTP, WebSocket e WebRTC nativa completa
Todas as rotas expostas em `http://127.0.0.1:8095`:

| Rota | Método | Para que serve |
| :--- | :---: | :--- |
| `/transcribe` | `POST` | Envia arquivo de áudio (upload multipart) e recebe transcrição completa com metadados acústicos, DNSMOS, biometria e locutores. |
| `/transcribe/path` | `POST` | Transcreve um arquivo já salvo no disco local sem reenviar bytes pela rede. |
| `/v1/audio/transcriptions` | `POST` | Endpoint *drop-in* compatível com OpenAI Whisper API (`json`, `text`, `verbose_json`). |
| `/compare` | `POST` | Compara lado a lado Whisper puro ("Sem Sistema") vs Adaptive STT v7.0 ("Com Sistema"). |
| `/stream` | `WS` | Streaming nativo em tempo real (`?mode=ultra_fast&only_me=1&diarize=1&online_denoise=1&encoding=pcm16|opus`). |
| `/v1/listen` | `WS` | Streaming *drop-in* compatível com Deepgram. |
| `/v1/webrtc/offer` | `POST` | Inicia sessão WebRTC DTLS-SRTP Opus com DataChannel JSON (ideal para navegadores e acesso remoto via internet). |
| `/v1/webrtc/sessions` | `GET` / `DELETE` | Lista ou encerra sessões WebRTC ativas. |
| `/enroll-voice` | `POST` | Cadastra nova voz de referência (gera vetores 192-D TitaNet + ReDimNet + amostra VoxLock). |
| `/vocabulary` | `POST` | Adiciona nomes próprios, siglas ou termos técnicos para reforço (*hotwords*). |
| `/feedback` | `POST` | Ensina uma correção permanente (`wrong_surface` → `validated_right`). |
| `/calibrate-noise-floor` | `POST` | Calibra o piso de ruído ambiente da sala com alguns segundos de silêncio. |
| `/aec/toggle` | `POST` | Liga ou desliga o cancelamento de eco ao vivo usando o loopback WASAPI do Windows. |
| `/health`, `/capabilities`, `/metrics`, `/metrics/prometheus` | `GET` | Telemetria de saúde, recursos ativos, latências p50/p95/p99, RAM e estado da GPU (`CLOSED`/`OPEN`/`HALF_OPEN`). |

#### Variáveis de ambiente úteis para rede / segurança (WAN)
- `ADAPTIVE_STT_API_KEY`: exige chave em `X-API-Key`, `Authorization: Bearer ...` ou `?token=...` no WebSocket.
- `ADAPTIVE_STT_CORS_ORIGINS`: lista separada por vírgulas de domínios autorizados (padrão `*`).
- `ADAPTIVE_STT_ICE_SERVERS`: JSON com servidores STUN/TURN para WebRTC atravessar NAT/internet.
- `ADAPTIVE_STT_MAX_WS` / `ADAPTIVE_STT_MAX_TURN_SEC`: limites anti-OOM de sessões e duração máxima de turno (`16` sessões / `45s`).
- **HTTPS / WSS nativo:** passar `--ssl-certfile cert.pem --ssl-keyfile key.pem` ao comando `cli.py serve`.

### Forma 5 — Linha de comando (CLI)
```powershell
# Transcrever arquivo direto no terminal
F:\ADAPTIVE_STT_ENGINE\adaptive_stt.cmd transcribe "C:\caminho\audio.wav"

# Matricular voz do dono a partir de uma pasta de áudios
F:\ADAPTIVE_STT_ENGINE\adaptive_stt.cmd enroll-voice "D:\Minha voz para usar nos modelos de treinamento"

# Registrar uma correção de palavra
F:\ADAPTIVE_STT_ENGINE\adaptive_stt.cmd feedback "eter mind" "AetherMind"
```

---

## 7. Resultados Reais Provados (v7.0) e Limites Honestos

### Números medidos empiricamente
- **Google FLEURS PT-BR (100 clipes, 2.552 palavras, múltiplas vozes):**
  - `superhuman_dual`: **WER `7,92%`** · CER `4,75%` · RTF mediano `0,398` (`2,51×` mais rápido que tempo real) · `3` intervenções do árbitro Qwen3.
  - `ultra_fast`: **WER `8,70%`** · CER `5,35%` · RTF mediano `0,1524` (`6,56×` mais rápido que tempo real).
- **RULER PT-BR (35 comandos curtos, 204 palavras):**
  - `ultra_fast`: **WER `4,90%`** · latência mediana **`557 ms`** (`superhuman_dual`: WER `6,37%`, `1054 ms`).
- **Streaming ao vivo (`160 ms`):** primeira palavra (`TTFT`) em **`114,34 ms`** (mediana `117,67 ms`/passo).
- **Biometria Dual ("Só Minha Voz"):** **`FAR = 0,0%` / `FRR = 0,0%`** (`TitaNet = 0,8056`, `ReDimNet-B2 = 0,7205`, voz externa bloqueada com `0,1173`).
- **Caos e Concorrência (Aprovado no `AetherMind_Strict_Auditor.py`):** **8 clientes simultâneos** (`2` HTTP Ogg/Opus + `2` WS Opus com `10%` de pacotes perdidos recuperados por PLC + `2` Deepgram PCM + `2` WebRTC DTLS-SRTP) **com queda forçada da GPU Vulkan no meio do tráfego e auto-cura automática de volta para `CLOSED`**, `0` erros e `0` vazamentos de disco/sessão.
- **Cancelamento de eco WebRTC AEC3:** **`63,48 dB` ERLE** em eco direto de fala e **`18,55 dB` ERLE** em ensaio Hardware-in-the-Loop (loopback WASAPI físico + ruído real do microfone).

### Limites honestos que qualquer pessoa nova precisa conhecer
1. **Consumo de memória RAM:** sob carga intensa com múltiplos modelos carregados, o processo da API ocupa entre **`~2,2 GB` e `~4,0 GB` de RAM** (há evicção automática por inatividade para modelos pesados, mas rodar vários servidores LLM pesados ao mesmo tempo na mesma máquina de 32 GB pode pressionar a memória virtual do Windows).
2. **Eco físico pelo ar sem fone (`NAO VERIFICADO`):** validado em software e Hardware-in-the-Loop, porém ainda pendente de teste presencial com caixas de som/TV em volume alto vazando diretamente pelo ar até o microfone.
3. **Portabilidade para outro computador:** parte dos pesos grandes (`Parakeet`, `Nemotron`, `Sortformer`, `LiveKit`, `ReDimNet`, `DNSMOS`, `Whisper Q8`, `Qwen3`) reside fora da pasta raiz, em `C:\VoiceRuntime_Models` e `F:\data\models`. Ao migrar de máquina, é necessário levar essas pastas ou ajustar os caminhos em `F:\ADAPTIVE_STT_ENGINE\engine\config.py`.
