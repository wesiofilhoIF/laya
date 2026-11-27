# Progresso do treinamento Laya

## Fase atual

Treino piloto concluído e avaliado; ONNX e integração shadow testados. O pool exploratório de dez consultas reais foi rotulado, validado e comparado entre modelos; a regressão de falsos negativos impede filtragem e expansão V1. Estado detalhado em `training_state.json`.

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
- [x] Dataset piloto final validado em `datasets/synthetic/pilot-strata_inkling-2-mini-sq-10/final/`: 350/75/75, sem duplicatas exatas ou pares entre documentos de splits diferentes. Todos são rótulos da professora sem revisão humana.
- [x] Dry-run oficial final: 700 decisões de treino e 150 de validação válidas, sem descartes; previsão de 160 atualizações, 4 épocas.
- [x] Full fine-tuning CUDA concluído em 101,08 s, checkpoint `models/laya/pilot/`; losses 0,8925 / 0,6360 / 0,5974 / 0,5769. Pico amostrado 6.687 MiB VRAM, 2.851,6 MiB RSS, 72,02 °C, GPU 100%.
- [x] Na validação separada e rotulada pela professora, acurácia agregada do trainer passou de 0,7133 a 0,8000. O trainer alertou sobre scheduler e calibração com apenas 39 itens score e 31 noul; investigar antes de promover ou expandir.
- [x] Comparação por classe com mesmo limite de 512 tokens: na validação, falsos negativos de relevância direta subiram de 4/53 para 9/53; no teste separado, de 6/61 para 15/61. Em suficiência, teste passou de 6/61 para 16/61. Rótulos são da professora. Expansão V1 e filtragem ficam bloqueadas pelo critério de falsos negativos até investigação.
- [x] Exportador oficial Laya v0.5.6 (`309f865eb2373ffaf1b9e375f30496841492d7b0`) produziu ONNX FP32 e INT8. Verificação FP32 passou batches 1–3; INT8 falhou batch 2 por diferença 0,13 versus tolerância 0,10.
- [x] Validação FP32 ONNX CPU teve a mesma matriz de confusão e contagens de suficiência do PyTorch CUDA; primeiras medições de tempo foram salvas em `benchmarks/pilot-validation-onnx-fp32.json`. Avaliação INT8 CPU em andamento.
- [x] INT8 avaliado na validação: 15 falsos negativos de relevância direta, contra 9 no FP32. Não aprovado.
- [x] ONNX FP32 CPU, oito threads e batch 1, em 75 trechos: p50 428,7 ms, p95 548,4 ms, p99 560,7 ms; pico RSS amostrado 2.115 MiB; `CPUExecutionProvider`.
- [x] Implementada integração shadow desativada por padrão, com fila limitada, timeout, fallback e serviço local ONNX CPU. Teste de integração com consulta fictícia retornou HTTP 200 e resultados de busca idênticos com/sem shadow. Serviço de teste encerrado; produção não reiniciada.
- [x] Aviso do scheduler investigado no código instalado: `GradScaler` pode não chamar o otimizador em gradiente não finito, enquanto o trainer avança o scheduler. O aviso observado indica que o primeiro avanço ocorreu antes de uma chamada efetiva ao otimizador; a quantidade total de passos pulados não foi registrada.
- [x] Recuperação limitada de CUDA OOM implementada: reduzir micro-batch, ajustar acumulação, depois reduzir max-len, sempre em diretório novo e sem CPU; teste simulado preservou checkpoint. Não houve OOM real neste piloto.
- [x] Inspeção de validação: nenhum dos 9 falsos negativos de relevância direta estava entre os 7 estados truncados. Nenhum dos 75 estados teve probabilidade de irrelevância >= 0,5; havia apenas 2 rótulos irrelevantes, insuficientes para calibrar filtro.
- [x] Amostra adicional preparada do SQLite somente leitura: 90 pares, 30 consultas reais, 11 documentos do grupo de teste, com remoção de credenciais e exclusão por similaridade textual >= 0,90 das consultas sintéticas de treino e validação. Rotulagem local Inkling em execução; idioma marcado como indeterminado e sem revisão humana.
- [x] Rotulagem real concluída e validada: 90 pares/30 consultas; 29 irrelevantes, 42 relacionados, 19 diretamente relevantes. Professora descarregada pelo Hub após conferência da fila ComfyUI.
- [x] Nos 90 pares reais, o modelo original teve 3/19 falsos negativos em relevância direta e o piloto 11/19; acurácia de relevância 0,2333 e 0,5222, respectivamente. Suficiência teve 1/14 e 3/14 falsos negativos. Rótulos são da professora.
- [x] Comparados cosseno, BGE registrado, Laya original e Laya piloto apenas nos três trechos rotulados por consulta; relatório em `benchmarks/real-collected-ranking.json`. Esse recorte não mede Recall@5/10 do Qdrant completo.
- [x] Controle com seed 123 treinado na RTX 4070: 95,89 s e pico de 6.713 MiB. Na validação, 7/53 falsos negativos diretos e 7/53 de suficiência, contra 4/53 e 1/53 no original; não passou o gate.
- [x] Repetição instrumentada da seed 123 para investigar scheduler: 160 tentativas do GradScaler, 159 chamadas efetivas ao AdamW, 1 passo pulado; 95,88 s e pico 6.713 MiB. Não foi estabelecida relação causal com a regressão de falsos negativos.
- [x] Implementado replay determinístico em `synthetic_training/replay.py`, excluindo documentos e consultas de conjuntos reservados e preservando proveniência; teste offline de isolamento passou. Ainda falta aplicá-lo em um ciclo incremental validado.
- [x] Simulada uma regra conservadora fixada na validação: descartar somente probabilidade de suficiência <0,20 em estados não truncados. Validação: 5/75 descartados, 0 respostas diretas perdidas; teste sintético: 13/75 descartados, 7 respostas diretas perdidas; amostra real: 18/90 descartados, nenhuma resposta direta perdida. Rótulos da professora; regra reprovada e não ativada.
- [x] Recuperados Qdrant top 30 e BGE para dez consultas reais e criada união top 10 de cada: 153 pares. A busca é exploratória com 120 trechos de documentos do grupo de treino, 14 de validação e 19 de teste; não é avaliação independente por documento. Os 153 rótulos Inkling foram salvos e validados, hashes conferem; professora descarregada, GPU em 237 MiB e 0% após descarga.
- [x] Predições CUDA e ranking no pool exploratório: base e piloto sobre 153 pares (`benchmarks/retrieval-base.json`, `benchmarks/retrieval-pilot.json` e predições); `evaluate_retrieval_pool` em `benchmarks/retrieval-exploratory-ranking.json`. FN de relevância direta 6/43 no base e 24/43 no piloto; o piloto não superou o BGE em recall/nDCG do pool e não foi promovido. Análise exploratória: 120/153 trechos vêm do grupo de treino.

## Pendências imediatas

- [x] Implementar e inicializar cache/checkpoints do pipeline.
- [x] Gerar, validar e gravar 500 pares sintéticos em splits por grupos.
- [x] Preparar uv, validar CLI/dependências e dry-run.
- [x] Treinar piloto na RTX 4070 e medir recursos.
- [x] Avaliar piloto e modelo original por classe; exportar ONNX e testar FP32/INT8 e configurações de CPU.
- [ ] Investigar causas dos falsos negativos e possível instabilidade de FP16; ampliar avaliação humana e estabelecer baselines Qdrant/BGE completos antes de V1.
- [ ] Aplicar replay em um ciclo incremental validado e testar recuperação de CUDA OOM sob falha real controlada quando viável.
- [ ] Avaliar recuperação completa Qdrant/BGE com conjunto independente maior e revisado por humanos, incluindo Recall@5/10.

## Retomada

1. Ler este arquivo, `AGENTS.md`, `training_state.json`, `TRAINING_DECISIONS.md` e `TRAINING_RESULTS.md`.
2. Conferir checkpoints/datasets privados em `datasets/` e `models/` antes de executar o pipeline.
3. Consultar o Hub/RAG via localhost e confirmar o estado real da VRAM; não confiar apenas nesta nota.
4. Retomar da primeira etapa marcada como pendente sem sobrescrever artefatos válidos.

## Próximo passo exato

Não promover modelo nem limiar. Próxima etapa: montar avaliação independente em documentos reservados e consultas reais com revisão humana, medir Recall@5/10 do Qdrant completo e do BGE, e investigar a regressão de falsos negativos antes de considerar V1 ou filtragem. O pool exploratório contaminado não serve para ajuste.
