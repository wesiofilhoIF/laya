# Resultados efetivamente medidos

## Auditoria — 2026-11-27

| Item | Medição |
|---|---:|
| GPU | NVIDIA GeForce RTX 4070 |
| VRAM total | 12.282 MiB |
| VRAM antes da descarga do modelo Strata | 11.478 MiB usados; processo Strata 11.212 MiB |
| VRAM depois da descarga solicitada pelo usuário | 239 MiB usados |
| Temperatura depois da descarga | 34 °C |
| Utilização GPU depois da descarga | 0% |
| PyTorch | 2.14.0+cu132 |
| CUDA do PyTorch | 13.2 |
| `torch.cuda.is_available()` | `true`, 1 device |
| Disco em `/home` | 294 GiB livres de 932 GiB |
| Vault (consulta mais recente) | 154 notas; 152 documentos técnicos carregados |
| Coletor (primeiro snapshot) | 4.674 consultas, 17.251 chunks, 1 consulta com feedback positivo, 2 chunks rotulados |
| Coletor (reconsulta antes de gerar dados) | 4.677 consultas, 17.266 chunks, 1 feedback positivo, 2 chunks rotulados; `ready_for_training=false` |
| Laya trainer | 0.5.6; opções conferidas na CLI instalada |
| Ambiente uv | Python 3.12.15, PyTorch 2.15.0+cu132, CUDA 13.2, Transformers 5.24.1, Pydantic 2.14.4, httpx 0.29.0 |
| Testes unitários offline | 19 passaram no ambiente isolado |
| Smoke test Qdrant | 5 candidatos recuperados; coletor de produção não tocado |
| Professor Inkling | 3/3 controles; 22,782 s com carga fria; 1.661 tokens de prompt + 392 de conclusão |
| Professor Ornith | 2/3 controles; hardware diferente recebeu relevância 2 e suficiência falsa |
| Professor Qwen | Rota terminou com erro HTTP em 5,01 s; sem resultado válido de qualidade |
| GPU após avaliação Inkling | 11.478 MiB usados, 447 MiB livres, 38,88 °C, 0% de utilização; Inkling mantido para geração |
| RAM durante a preparação do piloto | 31 GiB usados, 17 GiB livres, 30 GiB disponíveis |
| Consultas sintéticas propostas | 456 (229 pt, 152 en, 75 mistas) em 152 documentos |
| Estilos de consulta | 158 diretas, 142 técnicas, 63 com erro leve, 93 informais |
| Candidatos consultados no Qdrant | 2.736 pares, com trecho-fonte e candidatos recuperados |
| Rotulagem sintética | 351 pares salvos na última amostra: 336 treino, 15 teste; todos gerados pela professora, sem revisão humana |
| Primeiros 60 rótulos (argmax) | Relevância 0: 15, 1: 20, 2: 25; suficiência false: 35, true: 25; 34 pt, 18 en, 8 mistas |
| Primeiros 60 candidatos | 49 retornados pelo Qdrant; 11 evidências do documento-fonte |
| Lote após ajuste | 3 casos; respostas de 348 e 353 tokens em 7 s por chamada nos logs do motor; sem novos 502 até este registro |
| GPU durante rotulagem | 11.478 MiB usados, 447 MiB livres; 58,92 °C e 96% de utilização numa amostra |
| Dry-run preliminar oficial | 213 linhas, 426 decisões válidas, 0 descartadas; 384 itens após separação de calibração, 96 atualizações previstas para 4 épocas. Não é treinamento. |
| Verificação preliminar de consultas | 456 consultas; nenhum par entre splits com similaridade textual normalizada >= 0,90; sem garantia contra duplicatas semânticas |
| Dataset final | 500 pares sintéticos rotulados pela professora: treino 350, validação 75, teste 75; sem revisão humana |
| Dry-run final | 700 decisões de treino e 150 de validação válidas; zero descartes; 160 atualizações previstas |
| Treino CUDA piloto | 4 épocas, encoder completo, soft-ce, 101,08 s; pico amostrado VRAM 6.687 MiB, RSS 2.851,6 MiB, temperatura 72,02 °C, GPU 100% |
| Loss média por época | 0,8925; 0,6360; 0,5974; 0,5769 |
| Validação contra professora | Acurácia agregada 0,7133 antes e 0,8000 depois; loss 1,0931 → 0,6204; ECE 0,1612 → 0,1147. Não é qualidade validada por humanos. |
| Avisos | Trainer alertou scheduler/optimizer e calibração em amostras pequenas (39 score, 31 noul); investigação pendente |
| Relevância direta — validação | Falsos negativos original 4/53, piloto 9/53; mesmo limite de 512 tokens, rótulos da professora |
| Relevância direta — teste | Falsos negativos original 6/61, piloto 15/61; acurácia original 0,7467, piloto 0,7333; rótulos da professora |
| Suficiência — teste | Original TP 55, FN 6, FP 12, TN 2; piloto TP 45, FN 16, FP 1, TN 13 |
| Truncamento — 512 tokens | 7/75 estados na validação e 13/75 no teste, para ambos os modelos |
| ONNX FP32 | Exportador oficial verificou batches 1–3; maior diferença de probabilidade 2,62e-6; matriz de validação na CPU igual à de PyTorch CUDA |
| ONNX INT8 | Gerado mas falhou na verificação oficial em batch 2: diferença de probabilidade 0,13, tolerância 0,10; não aprovado |
| CPU ONNX FP32, 4 por batch | Mediana preliminar 2.435 ms/batch, 19 batches, threads padrão; CPU ocupada e sem estudo de threads; não é benchmark final |
| CPU ONNX FP32, 8 threads, batch 1 | 75 trechos: p50 428,7 ms, p95 548,4 ms, p99 560,7 ms; RSS amostrado 2.115 MiB; somente CPUExecutionProvider |
| CPU ONNX FP32, batch 4 | 8 threads: p50 2.168,7 ms; 4 threads: p50 3.015,1 ms; 19 batches com comprimentos variáveis, incluindo um lote incompleto |
| CPU ONNX INT8, 8 threads, batch 4 | p50 1.603,1 ms; 15 falsos negativos de relevância direta na validação contra 9 no FP32; verificação oficial falhou |
| Shadow local | HTTP 200 com consulta sintética; resultados de busca iguais com/sem shadow; flag desligada por padrão; serviço de teste encerrado |
| Análise de truncamento na validação | 0 dos 9 falsos negativos de relevância direta estavam entre os 7 estados truncados |
| Classe irrelevante na validação | Apenas 2/75 exemplos; nenhum dos 75 teve probabilidade de classe 0 >= 0,5. Não há base para calibrar filtro confiável |
| Recuperação CUDA OOM | Teste simulado: micro-batch 2→1, acumulação 8→16, diretório novo e checkpoint preservado; sem teste de OOM real |
| Consultas reais rotuladas | 90 pares de 30 consultas, 11 documentos no grupo de teste; 29 classe 0, 42 classe 1, 19 classe 2; sem revisão humana |
| Relevância direta — consultas reais | Original FN 3/19, piloto FN 11/19; acurácia original 0,2333, piloto 0,5222 |
| Suficiência — consultas reais | Original TP 13, FN 1, FP 74, TN 2; piloto TP 11, FN 3, FP 8, TN 68 |
| Ranking em subconjunto coletado | Três trechos selecionados por consulta; em 11 consultas com resposta direta, MRR: cosseno 0,8030, BGE registrado 0,9091, Laya original 0,7576, piloto 0,9545. Rótulos da professora; não é recuperação completa ou Recall@5/10 |
| Seed 123 — treino | 95,89 s; 6.713 MiB de pico VRAM; loss por época 0,8611 / 0,6371 / 0,5938 / 0,5771 |
| Seed 123 — validação | FN de relevância direta 7/53 e de suficiência 7/53; no original 4/53 e 1/53. Não passou o gate de falsos negativos |
| Seed 123 instrumentada | 95,88 s; 160 tentativas do GradScaler, 159 chamadas efetivas ao AdamW, 1 passo omitido; pico VRAM 6.713 MiB. Não prova causa dos falsos negativos |
| Regra fixa de descarte experimental | Suficiência <0,20 e sem truncamento, selecionada apenas na validação. Validação: 5/75 descartados, 0 respostas diretas perdidas; teste sintético: 13/75, 7 respostas diretas perdidas; consultas reais: 18/90, 0 respostas diretas perdidas. Referência da professora, regra não aprovada |
| Pool exploratório Qdrant/BGE | 153 pares rotulados em 10 consultas; 38 classe 0, 72 classe 1, 43 classe 2; 120 trechos de documentos do grupo de treino, 14 de validação e 19 de teste |
| Predições no pool exploratório (CUDA, batch 4, 512 tokens) | Base: acurácia de relevância 0,2941, FN direto 6/43, suficiência TP 36/FP 107/TN 10. Piloto: acurácia 0,4706, FN direto 24/43, suficiência TP 19/FN 17/FP 28/TN 89. 34 estados truncados em ambos. Rótulos da professora, sem revisão humana |
| Ranking no pool julgado (10 consultas, 8 com resposta direta) | Qdrant: P@5 0,3400, recall@5 0,4055, MRR 0,7431, nDCG@10 0,6531. BGE: 0,4800 / 0,6429 / 0,6917 / 0,8291. Qdrant+piloto: 0,3800 / 0,4680 / 0,7708 / 0,6503. BGE+piloto: 0,4200 / 0,5729 / 0,7708 / 0,8196. Recall é relativo à união julgada dos top 10, não ao corpus |
| Interpretação do pool | Piloto melhora MRR sobre o BGE, mas piora FN de relevância direta e não melhora recall@10 (0,6414 nos variantes Qdrant); BGE+piloto fica abaixo do BGE sozinho em P@5, recall@5 e nDCG@10. Nenhuma promoção ou ajuste de limiar autorizado |

## Comparativos

O usuário escolheu Inkling para a geração do piloto após ele passar todos os controles disponíveis. O conjunto é pequeno e não revisado por humanos. Nenhum reranker treinado foi avaliado. Valores da documentação upstream não são resultados locais.

## Próxima medição

Salvar no manifesto de cada run: modelo professor, versões e revisão, latência e tokens, contagem de exemplos, loss/época, atualizações do otimizador, picos de VRAM/RAM, temperatura, utilização, tempo e métricas no teste independente.
