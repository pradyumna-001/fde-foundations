# Step 1 — Hands-on de segunda (21/12, 08:00–12:00)

Na sexta à noite você leu precision/recall, matriz de confusão e train/validation/test splits, e parou cansado antes de bias-variance, logits/softmax e gradient descent. Segunda começa fechando essa leitura que faltou — depois é **construir a régua com as próprias mãos** e sair com a prova pública do Step 1.

Regra da sessão (a sua): hands-on do zero. Nada de `sklearn.metrics` — você implementa as métricas em numpy puro. Os testes em `test_avaliador.py` são o seu autocheque; eles não contêm a solução.

## Ordem da manhã (4h)

1. **08:00–08:30 — Fechar a leitura que faltou.** Primeiro alvo (5 min, sem ler): diga com suas palavras o que são TP/FP/FN/TN e responda a pergunta que ficou aberta na sexta — num sistema de cliente, o que custa mais: responder errado ou não responder? Depois leia bias-variance e logits/softmax (links abaixo); gradient descent só como refresh conversacional (epoch/batch/iteration) pela lista do Step 1 no repositório, se sobrar tempo.
2. **08:30–10:00 — Parte 1: o avaliador** (`avaliador.py`, os 4 grupos de funções, incluindo precision@k/recall@k).
3. **10:00–11:00 — Parte 2: limiar e custo** (experimento A, usando o seu avaliador — sem funções novas).
4. **11:00–11:30 — Parte 3: o experimento do vazamento** (experimento B).
5. **11:30–12:00 — Publicar a prova** (ver "Prova pública" abaixo).

## Leituras de referência (links verificados em 18/12/2026)

- [Precision vs Recall](https://outcomeschool.com/blog/precision-vs-recall)
- [How does a confusion matrix work?](https://outcomeschool.com/blog/confusion-matrix)
- [Why do we split data into train, validation, and test sets?](https://outcomeschool.com/blog/train-validation-test-split)
- [How does the Bias-Variance Tradeoff work?](https://outcomeschool.com/blog/bias-variance-tradeoff)
- [What are Logits in Machine Learning?](https://outcomeschool.com/blog/logits-in-machine-learning)
- [What is the Softmax Function and How Does It Work?](https://outcomeschool.com/blog/softmax-function)
- Repositório: [Forward Deployed Engineer Roadmap](https://github.com/amitshekhariitbhu/forward-deployed-engineer-roadmap) — Step 1: AI and Machine Learning Essentials

## Parte 1 — O avaliador (do zero, só numpy)

Em `avaliador.py`, implemente:

1. `matriz_confusao(y_true, y_pred)` → devolve `(tp, fp, fn, tn)` como inteiros.
2. `precision(tp, fp)`, `recall(tp, fn)`, `f1(p, r)` → floats; defina o comportamento quando o denominador é zero (retorne 0.0 e documente por quê).
3. `avaliar(y_true, y_pred)` → dict com tp/fp/fn/tn, precision, recall, f1 e acurácia.
4. `precision_at_k(relevantes, k)` e `recall_at_k(relevantes, total_relevantes, k)` — a ponte para RAG: `relevantes` é uma lista de 0/1 na ordem em que o sistema devolveu os documentos.

Rode `python test_avaliador.py` (ou `python -m pytest test_avaliador.py -v`) até ficar tudo verde. Se travar por mais de 15 minutos numa função, volte ao papel: desenhe a matriz 2×2 e derive a fórmula de novo antes de olhar qualquer dica.

## Parte 2 — Limiar e custo (o cenário é o seu)

O arquivo `dados_leads.py` traz 40 mensagens de WhatsApp de uma loja de motos, cada uma com um `score` (0–1, saída de um classificador hipotético) e o rótulo real `lead_quente` (1 = era lead de verdade).

**Experimento A:**

1. Para limiares de 0.1 a 0.9 (passo 0.1), calcule precision, recall e F1 com o seu avaliador.
2. Monte a tabela e responda por escrito (no seu texto da prova):
   - Qual limiar maximiza o F1?
   - Suponha que um FP custa R$ 5 (tempo do vendedor respondendo quem não compra) e um FN custa R$ 80 (lead perdido que fecharia uma parcela). Qual limiar minimiza o custo total `5·FP + 80·FN`? Ele é o mesmo do F1 máximo? Por quê?
   - Escreva a frase que você diria ao dono da loja explicando a escolha do limiar sem usar as palavras "precision" e "recall".

## Parte 3 — O experimento do vazamento

**Experimento B** (em `vazamento.py`, esqueleto pronto):

1. Gere os pontos da curva com ruído usando `gerar_dados()` de `vazamento.py` (40 pontos, semente fixa — poucos de propósito: é o cenário em que o grau alto decora o ruído e o erro de teste explode).
2. Ajuste um polinômio de grau alto (ex.: 12) **e avalie no mesmo conjunto de treino**. Anote o erro.
3. Agora separe treino/teste (70/30) **antes** de ajustar, ajuste só no treino e avalie no teste. Anote o erro.
4. Repita com grau 1 e grau 4. Monte a tabela grau × erro-treino × erro-teste.
5. Responda por escrito: onde está o vazamento no passo 2? Qual grau você entregaria a um cliente, e qual número você mostraria para ele — o do treino ou o do teste? Conecte com o FinAgent: por que os evals da issue #194 precisam de um conjunto de casos que o sistema nunca viu durante o ajuste de prompt?

## Prova pública (fecha o Step 1)

Publique um repositório ou gist com:

- `avaliador.py` + `test_avaliador.py` verdes;
- a tabela do Experimento A e suas três respostas;
- a tabela do Experimento B e suas respostas;
- um parágrafo final: "o que eu explicaria a um cliente sobre por que a acurácia sozinha mente" (use o exemplo do classificador preguiçoso: 99% de acurácia, recall zero).

Critério de saída (o seu): explicar limiar precision/recall, vazamento e overfitting com as suas palavras, sem ler. Se conseguir, o Step 1 fecha e a terça começa no Step 2.

## Dicas (só se travar de verdade)

- TP/FP/FN/TN: a primeira palavra diz se o sistema acertou (True/False); a segunda, o que ele previu (Positive/Negative).
- Precision lê a **linha** dos "sim" do sistema: TP/(TP+FP). Recall lê a **coluna** dos "sim" reais: TP/(TP+FN).
- precision@k: dos k primeiros documentos devolvidos, quantos eram relevantes. recall@k: de todos os relevantes que existem, quantos apareceram nos k primeiros.
- No Experimento B, se o erro de teste do grau 12 não explodir, aumente o ruído ou reduza os pontos de treino — o fenômeno que você quer ver é erro-treino ≈ 0 com erro-teste alto.
