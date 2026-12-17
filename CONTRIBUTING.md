# Contributing to ADAPTIVE STT ENGINE

Obrigado pelo interesse em contribuir com o **ADAPTIVE STT ENGINE**!

## Regras de Ouro do Repositório

1. **Privacidade Biométrica Zero-Leak:** nunca faça commit de arquivos `.wav`, `.npy`, `.sqlite3`, perfis vocais (`learning_store/*_voice_profile.json`), logs (`logs/`) ou artefatos temporários (`runs/`).
2. **Sem Pesos ou Binários no Git:** arquivos `.onnx`, `.gguf`, `.bin`, `.dll` e `.exe` devem permanecer fora do controle de versão e documentados em [`docs/MODEL_SETUP.md`](docs/MODEL_SETUP.md).
3. **Sem Degradação Silenciosa:** toda alteração em rotas de streaming (`/stream`, `/v1/listen`, `/v1/webrtc/offer`) ou pipeline de transcrição deve preservar serialização JSON segura (`jsonable_encoder` / `model_dump(mode="json")`), comportamento *Zero-Copy RAM* (`0` arquivos criados em `runs/` quando `persist_artifacts=False`) e *graceful degradation* quando um modelo opcional não está instalado.
4. **Verdade Empírica em Benchmarks:** qualquer número adicionado ao `README.md` deve vir de execução reproduzível dos scripts em `benchmarks/` e `tests/`.

## Fluxo de Desenvolvimento

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Verificar sintaxe de todos os módulos Python
python -m compileall -q engine audio acoustic recognition intelligence learning api integration dashboard benchmarks tests

# 3. Rodar suíte de testes unitários
python tests/test_unit_core.py -v
```

## Pull Requests
- Descreva claramente **o problema resolvido**, **o impacto em latência/WER/memória** e **quais testes foram executados**.
- Mantenha compatibilidade *drop-in* com os endpoints OpenAI (`/v1/audio/transcriptions`) e Deepgram (`/v1/listen`).
