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
| Testes unitários offline | 12 passaram no ambiente isolado |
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
| Pares finais / treino | Ainda não validados / não iniciado |

## Comparativos

O usuário escolheu Inkling para a geração do piloto após ele passar todos os controles disponíveis. O conjunto é pequeno e não revisado por humanos. Nenhum reranker treinado foi avaliado. Valores da documentação upstream não são resultados locais.

## Próxima medição

Salvar no manifesto de cada run: modelo professor, versões e revisão, latência e tokens, contagem de exemplos, loss/época, atualizações do otimizador, picos de VRAM/RAM, temperatura, utilização, tempo e métricas no teste independente.
