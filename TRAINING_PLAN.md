# Plano de treinamento sintético do Laya

## Objetivo

Especializar o Laya multilingual (~322M parâmetros) para julgar relevância (0/1/2) e suficiência de trechos do RAG local. Treinar full fine-tuning na RTX 4070 e servir somente em CPU após avaliação.

## Fases e gates

1. **Auditoria** — hardware/CUDA, VRAM, serviços, versões, coletor, Vault e contratos do RAG. Concluída em 2026-11-27; detalhes em `TRAINING_RESULTS.md`.
2. **Implementação do pipeline** — implementada e em validação: loader seguro, geração de perguntas, consulta ao Qdrant, mineração, rotulagem estruturada com cache/retries, validação e splits sem contaminação.
3. **Professor piloto** — concluída para o piloto. O usuário escolheu Inkling, que passou 3/3 controles locais; Ornith passou 2/3; Qwen não concluiu por erro HTTP na rota. Os controles não equivalem a revisão humana.
4. **Dataset piloto** — gerar 500 pares sintéticos, manter provenance privada e validar balanço/duplicatas/splits. Não inventar exemplos humanos; consultas reais são uma trilha separada.
5. **Ambiente isolado e dry-run** — Python 3.12 via uv, Laya e dependências compatíveis; opções confirmadas e dry-run preliminar concluído. Repetir com os splits finais.
6. **Treino piloto** — teacher fora da VRAM, full encoder fine-tuning em CUDA, checkpoint por época e telemetria. Gate: sem OOM, loss finita, e comparação no conjunto de teste.
7. **Expansão V1** — até 3.000 pares apenas se o piloto mostrar ganho. Repetir avaliação independente e comparar soft-ce com RLCD.
8. **Exportação e serving** — exporter oficial ONNX; equivalência PyTorch/ONNX; FP32 e INT8 com métricas reais; CPU Ryzen 9; nenhuma VRAM.
9. **Integração opcional** — shadow mode, feature flag, threshold, métricas, fallback e rollback. Sem filtragem efetiva antes de validação/aprovação.
10. **Ciclos futuros** — replay e retraining manual versionado; nenhuma promoção automática.

## Metas de dados

- Piloto: 500 pares sintéticos.
- V1: 3.000 pares se houver ganho.
- V2/V3/V4: 10k/30k/50k somente em ciclos posteriores e com ganhos medidos.
- Composição de referência da V1: 70% sintéticos, 25% consultas reais rotuladas pelo professor e 5% humanos. Os 5% humanos ficam ausentes enquanto não houver revisão real.
- Snapshot mais recente do coletor: 4.677 consultas, 17.266 trechos, 1 feedback e 2 trechos marcados. O feedback humano é insuficiente para a meta de 5%.
