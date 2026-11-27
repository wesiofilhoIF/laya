# Regras do projeto de treinamento Laya

- Preservar os contratos e serviços existentes do RAG em `rag-cpu/`; não alterar consultas, feedback, índices ou configurações de produção sem necessidade.
- Tratar o Vault e o SQLite do coletor como dados privados. Toda chamada de professor deve ir somente ao Hub local (`127.0.0.1:20120`); nunca usar API externa para conteúdo do Vault.
- Remover credenciais antes de construir estados ou enviar texto ao professor. Não escrever texto bruto do Vault ou consultas reais em logs, mensagens de erro ou arquivos versionados.
- Não inferir rótulos humanos. Separar claramente exemplos sintéticos, consultas reais rotuladas pela professora e feedback humano existente.
- Usar o parser/chunker, embedder, Qdrant e adaptadores locais existentes quando aplicável; não registrar buscas de mineração no coletor de produção.
- Gerar JSONL conforme o schema oficial do Laya e manter proveniência em manifestos separados.
- Separar treino/validação/teste por grupos de documentos e consultas. Não usar teste para ajustar hiperparâmetros.
- Não encerrar processos para liberar GPU. Usar os endpoints de gerenciamento do Hub e conferir `nvidia-smi` antes/depois.
- Não promover nem ativar um reranker em produção automaticamente. Qualquer integração começa em shadow, com fallback aos resultados originais.
- Atualizar `TRAINING_PROGRESS.md`, `TRAINING_RESULTS.md` e `training_state.json` ao concluir cada fase. Registrar decisões em `TRAINING_DECISIONS.md`.
- Manter pesos, checkpoints, datasets derivados do Vault, manifestos com proveniência privada, caches e logs fora do Git.
- Testes unitários não podem usar rede real. Testes de integração e benchmarks devem ser explícitos e separados.
