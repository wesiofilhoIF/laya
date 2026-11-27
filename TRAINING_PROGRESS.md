# Progresso do treinamento Laya

## Fase atual

Rotulagem do piloto sintético com `strata/inkling-2-mini-sq-10`: 351 rótulos salvos na última amostra, para compor 500 exemplos após deduplicação e split por documento. Nenhum treinamento foi iniciado. A contagem corrente está em `training_state.json`.

## Concluído

- [x] Consultadas as três notas prioritárias do Vault e lidos os contratos locais do RAG.
- [x] Atualizadas as estatísticas atuais do coletor: 4.674 consultas, 17.251 trechos, 1 feedback positivo, 2 trechos rotulados; `ready_for_training=false`.
- [x] Confirmados Vault com 152 notas e serviços Qdrant :6333, Hub :20120, embeddings :8165 e BGE :8166.
- [x] Confirmado CUDA/PyTorch: RTX 4070 12.282 MiB, PyTorch 2.14.0+cu132, CUDA 13.2, `torch.cuda.is_available()=true`.
- [x] Usuário descarregou o modelo Strata via gerenciamento existente do Hub; após descarga, `nvidia-smi` mediu 239 MiB usados, 34 °C, 0% GPU.
- [x] Verificada documentação atual do repositório oficial Laya e variante multilingual no Hugging Face.
- [x] Implementado pipeline inicial em `synthetic_training/`, criado `uv.lock` e `.venv`.
- [x] Compatibilidade instalada: Laya 0.5.6, PyTorch 2.15.0+cu132, CUDA 13.2, Transformers 5.24.1; CUDA enumerou a RTX 4070.
- [x] Smoke test local: 151 notas técnicas autorizadas; Qdrant devolveu 5 candidatos; a mineração direta não tocou no coletor.
- [x] Testes offline no `.venv`: 9 passaram, incluindo contrato JSON local e retomada da geração por documento.
- [x] Snapshot renovado do coletor: 4.677 consultas, 17.266 chunks, 1 feedback positivo, 2 chunks marcados. O contador mudou desde a leitura inicial (4.674/17.251) enquanto os serviços continuam ativos.
- [x] Snapshot renovado do Vault: 154 notas; a avaliação/pipeline carregou 152 notas técnicas.
- [x] Inkling passou 3/3 controles de evidência em 22,782 s totais com carga fria; latência registrada da chamada: 22,779 s.
- [x] Comparação parcial: Ornith passou 2/3; Qwen não concluiu por erro HTTP na rota; usuário selecionou Inkling, que passou os 3 controles.
- [x] Compatibilidade do professor corrigida: NInfer rejeita `response_format`; agora usamos JSON instruído, validação Pydantic e `reasoning_effort=none`.
- [x] Checkpoint de geração por lote implementado em `query_batches.jsonl` para permitir retomada.
- [x] Após a avaliação, VRAM medida em 11.478 MiB usados/447 MiB livres, 38,88 °C e 0% de utilização; Inkling está carregado para geração.
- [x] Geração concluída: 152 documentos, 456 consultas únicas; 229 pt, 152 en, 75 mistas; estilos direct 158, technical 142, typo 63, informal 93.
- [x] Mineração Qdrant concluída: 2.736 pares candidatos, incluindo trecho-fonte e resultados recuperados; rotulagem em andamento.
- [x] Primeiro lote de rótulos: 6 exemplos validados via JSON do Strata e salvos nos checkpoints; 10 testes offline passaram após a correção.
- [x] Diagnóstico do 502: três respostas do lote de seis terminaram no motor Inkling (880–950 tokens), mas o Hub devolveu HTTP 502; um caso isolado foi validado em 3,22 s, 165 tokens.
- [x] Reduzido o lote de rotulagem de seis para três exemplos e o limite de saída de 1.000 para 600 tokens, com justificativa limitada a 12 palavras.
- [x] Pipeline retomado dos checkpoints; 60 exemplos estão persistidos e os dois primeiros lotes de três foram aceitos após a mudança.
- [x] Testes offline após a mudança: 10 passaram; `compileall` concluiu sem erros.
- [x] Após 165 rótulos, a professora retornou probabilidades que somavam 0,9 e esgotou as tentativas. A resposta foi rejeitada; o lote agora é dividido recursivamente em chamadas menores, descartando casos individuais ainda inválidos, sem inventar rótulos.
- [x] A representação `expected` é derivada da mesma resposta `gold`; a retomada verifica comprimentos e IDs duplicados dos checkpoints. Um teste offline cobre a divisão do lote e a rejeição individual; 11 testes passaram.
- [x] Corrigidos parser de temperatura decimal da GPU e localização do executável no ambiente uv para a futura etapa de treino.
- [x] Dry-run oficial preliminar com 213 linhas parciais: 426 decisões válidas, nenhuma descartada, 384 itens de treino após calibração e 96 atualizações previstas para 4 épocas. Repetir com os splits finais.
- [x] Após interrupção controlada durante chamada ao Hub, 336 rótulos foram preservados e os três checkpoints passaram na verificação de IDs, alinhamento e hashes. Pipeline retomado, agora priorizando teste e validação, com reserva de aproximadamente 10% em cada split.
- [x] A verificação offline de consulta normalizada por similaridade textual >= 0,90 encontrou zero pares entre splits nas 456 consultas propostas; não substitui auditoria semântica ou revisão humana.
- [x] `prepare_gpu` verifica a fila do ComfyUI antes de pedir ao Hub a descarga da professora. Testes offline: 12 passaram.

## Pendências imediatas

- [x] Implementar e inicializar cache/checkpoints do pipeline.
- [ ] Terminar a seleção sobreamostrada, deduplicar, validar e gravar 500 pares sintéticos em splits por grupos.
- [ ] Preparar uv, validar CLI/dependências e dry-run.
- [ ] Treinar piloto na RTX 4070 e medir recursos.

## Retomada

1. Ler este arquivo, `AGENTS.md`, `training_state.json`, `TRAINING_DECISIONS.md` e `TRAINING_RESULTS.md`.
2. Conferir checkpoints/datasets privados em `datasets/` e `models/` antes de executar o pipeline.
3. Consultar o Hub/RAG via localhost e confirmar o estado real da VRAM; não confiar apenas nesta nota.
4. Retomar da primeira etapa marcada como pendente sem sobrescrever artefatos válidos.

## Próximo passo exato

Monitorar a sessão ativa do pipeline (session id 62440) e `training_state.json`; após rotulagem, validar os splits e executar o dry-run oficial de `laya-train`. Se interrompido, retomar com `.venv/bin/python -m synthetic_training.pipeline --target-pairs 500 --teacher strata/inkling-2-mini-sq-10`.
