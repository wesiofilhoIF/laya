# Decisões técnicas do treinamento Laya

## Registro

### 2026-11-27 — Laya clássico multilingual

- Base escolhida: `multilingual`, subpasta HF do repositório `convaiinnovations/laya`, 321,91M parâmetros segundo os dados oficiais do projeto. O topo do repositório HF aponta ao checkpoint English 421,3M; não usar o default implicitamente.
- A documentação oficial confirma `--freeze-encoder` desligado por padrão. O treinamento deverá manter o encoder inteiro treinável.
- O trainer oficial aceita `score` e `noul`, usa JSONL `state/questions/expected` ou `gold`; `gold` permite distribuições probabilísticas da professora.
- A missão usa `relevance` score de 0 a 2 e `sufficient` noul. O treino inicial deve usar as distribuições `gold` e soft cross-entropy; `expected` será preservado para leitura e avaliação. RLCD será comparado em etapa posterior.

### 2026-11-27 — privacidade e proveniência

- Enviar documentos somente ao Hub em localhost; remover padrões de credencial antes de montar estados.
- Não reutilizar a exportação antiga do coletor com `include_unlabeled=True`: ela transforma `rerank_score > 1.0` em rótulo, proxy insuficiente para ground truth.
- Feedback humano disponível: um feedback de consulta e dois chunks marcados; não contar isso como 5% humano nem inventar rótulos.
- Consultas reais serão rotuladas e identificadas como tal em uma fase própria, sem misturá-las silenciosamente com sintéticos.

### 2026-11-27 — ambiente e hardware

- Usar Python 3.12 via uv. PyTorch de sistema é 2.14.0+cu132 e CUDA 13.2; o treinamento só começa depois de validar o Laya dentro do ambiente isolado.
- Gerenciar descarregamento pelo Hub; não matar workers Strata, NInfer, ComfyUI ou outros processos manualmente.
- A primeira execução de treino é piloto, CUDA explícita, encoder completo, mixed precision/checkpointing conforme suporte instalado e telemetria. CPU silenciosa é proibida.

### 2026-11-27 — limites de evidência

- Métricas publicadas pelo autor do Laya são de outras tarefas/modelos/GPU; não são resultado nem estimativa para este RAG.
- A INT8 oficial é dinâmica weight-only e pode degradar decisões. Só usar se os testes locais medirem equivalência aceitável.

### 2026-11-27 — ambiente uv e dependências

- Criado `.venv` separado e `uv.lock`; a instalação não alterou o Python do Hub.
- Resolução local: Python 3.12.15, Laya 0.5.6, PyTorch 2.15.0+cu132, CUDA 13.2, Transformers 5.24.1, Pydantic 2.14.4 e httpx 0.29.0. CUDA enumerou a RTX 4070.
- `laya-train --help` confirma `--eval-data`, `--base`, `--device`, `--epochs`, `--micro-batch`, `--grad-accum`, `--max-len`, `--loss`, `--seed` e `--dry-run`; `--freeze-encoder` existe mas não será passado.
- Compatibilidade de import/CUDA/CLI está verificada; o dry-run oficial e o treino ainda precisam validar tokenização e execução real.

### 2026-11-27 — professora escolhida e troca de VRAM

- O usuário escolheu `strata/inkling-2-mini-sq-10` como professora do piloto. No fixture local, passou 3/3 controles: positivo direto (relevância 2/suficiente), hardware diferente (relevância 1/insuficiente) e trecho sem relação (relevância 0/insuficiente). Tempo total medido com carga fria: 22,782 s; tokens: 1.661 prompt + 392 conclusão. É uma comparação pequena, não validação humana.
- `ninfer/ornith-1.5-35b-a3b-mtp` passou 2/3; marcou o controle de hardware diferente com relevância 2 e suficiência falsa. Qwen 3.8 não completou por erro HTTP na rota do Hub; não foi tratado como resultado de qualidade.
- O NInfer rejeita `response_format`; a integração usa instruções JSON, validação Pydantic e desliga raciocínio extenso por requisição (`reasoning_effort=none`). A tentativa anterior foi truncada no limite de saída e não gerou rótulos válidos.
- A primeira rotulagem do Inkling falhou com JSON inválido sem modo estruturado. A documentação local do Strata confirma suporte a `response_format=json_object`; ele agora é enviado apenas para IDs `strata/*`, não para NInfer. O primeiro lote de seis candidatos foi então validado, armazenado no cache e reutilizado pelo pipeline, que o salvou nos checkpoints de rótulos.
- A política local de transição para Strata não descarregou NInfer; o SQ-10 repetiu CUDA OOM tentando reservar 8,06 GiB com Ornith ocupando 10,2 GiB. A troca foi feita pelo endpoint `/v1/vram/unload` do Hub (sem encerrar processos à mão), que confirmou o descarregamento dos LLMs gerenciados. O ComfyUI permaneceu ativo e sua fila estava vazia.
- A geração de perguntas persiste um checkpoint por lote (`query_batches.jsonl`) e pode retomar após interrupção.
- Para rotulagem, usar lotes de três e `max_tokens=600`: o lote de seis teve três respostas finais de 880–950 tokens associadas a HTTP 502 no Hub. Um caso isolado passou com JSON válido (165 tokens, 3,22 s), e os dois primeiros lotes reduzidos foram aceitos. O ajuste reduz o risco de respostas estruturadas sem margem; a causa interna exata do 502 ainda não foi identificada.
- Respostas com probabilidades fora da tolerância continuam rejeitadas. Após falha do lote, tentar recursivamente grupos menores; se um caso individual continuar inválido, excluí-lo. `expected` deriva do mesmo `gold`, evitando inconsistência entre duas chamadas. Checkpoints divergentes interrompem a retomada para preservar os dados.
- Não avançar para V1 nem promover filtragem enquanto a regressão de falsos negativos persistir: no teste sintético com mesmo limite de 512 tokens, relevância direta passou de 6/61 no original a 15/61 no piloto; suficiência passou de 6/61 a 16/61. Isso é acordo com professora, não avaliação humana.
- A exportação FP32 oficial passou a verificação numérica, mas a INT8 falhou (batch 2, desvio 0,13 com tolerância 0,10). Preservar os arquivos para análise, sem selecionar INT8 para produção.
- O controle seed 123 teve 7/53 falsos negativos diretos na validação contra 4/53 no original; não aprovar V1. Repetição instrumentada contou 1 passo de otimização pulado de 160 tentativas, preservando os checkpoints das três execuções. A contagem não demonstra relação causal com o resultado.
- Regra conservadora exploratória fixada na validação (suficiência <0,20, sem truncamento) foi rejeitada após perder 7 respostas diretas no teste sintético. Não alterar limiar com base no teste nem ativar filtragem.
- A comparação no pool exploratório de 153 pares (120 do grupo de treino) não autoriza promoção: o piloto teve 24/43 falsos negativos de relevância direta contra 6/43 do original, e BGE+piloto ficou abaixo de BGE em P@5, recall@5 e nDCG@10, embora MRR tenha subido. O pool não é independente por documento e o recall é relativo à união julgada; manter BGE como comportamento atual, não ajustar limiares nessa amostra e não ativar filtragem ou V1.
