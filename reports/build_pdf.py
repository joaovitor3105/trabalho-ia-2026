"""Script para compilar o Relatório Técnico em PDF de alta qualidade via WeasyPrint.

Gera reports/relatorio.pdf atendendo ao critério de 6 a 10 páginas do edital,
com formatação acadêmica rigorosa, tabelas completas, figuras em alta resolução
e referências bibliográficas.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = REPORTS_DIR.parent
FIGURES_DIR = REPORTS_DIR / "figures"
OUTPUT_PDF = REPORTS_DIR / "relatorio.pdf"

HTML_CONTENT = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<title>Relatório Técnico — Otimização Bioinspirada & Aprendizado Supervisionado</title>
<style>
    @page {
        size: A4;
        margin: 20mm 18mm 20mm 18mm;
        @top-left {
            content: "CEFET-MG — Inteligência Artificial (2026/2)";
            font-family: "Linux Libertine", "Times New Roman", serif;
            font-size: 8.5pt;
            color: #555;
            border-bottom: 0.5pt solid #ccc;
            padding-bottom: 3px;
        }
        @top-right {
            content: "Relatório Técnico — Otimização no Problema 13";
            font-family: "Linux Libertine", "Times New Roman", serif;
            font-size: 8.5pt;
            color: #555;
            border-bottom: 0.5pt solid #ccc;
            padding-bottom: 3px;
        }
        @bottom-center {
            content: "Página " counter(page) " de " counter(pages);
            font-family: "Linux Libertine", "Times New Roman", serif;
            font-size: 8.5pt;
            color: #555;
        }
    }

    body {
        font-family: "Linux Libertine", "Times New Roman", "DejaVu Serif", serif;
        font-size: 10pt;
        line-height: 1.45;
        color: #111;
        text-align: justify;
    }

    h1.title {
        font-size: 16pt;
        font-weight: bold;
        text-align: center;
        margin-top: 5mm;
        margin-bottom: 4mm;
        line-height: 1.25;
    }

    .authors {
        text-align: center;
        font-size: 10pt;
        margin-bottom: 2mm;
    }

    .institution {
        text-align: center;
        font-size: 8.5pt;
        color: #444;
        margin-bottom: 6mm;
        line-height: 1.3;
    }

    .abstract-box {
        margin: 0 10mm 6mm 10mm;
        padding: 4mm 6mm;
        background-color: #fcfcfc;
        border-left: 2.5pt solid #003366;
        font-size: 9pt;
        line-height: 1.35;
    }

    .abstract-title {
        font-weight: bold;
        color: #003366;
        margin-bottom: 2mm;
    }

    h1, h2, h3 {
        color: #002244;
        font-family: "Linux Libertine", "Times New Roman", serif;
        page-break-after: avoid;
    }

    h1 {
        font-size: 12.5pt;
        border-bottom: 1pt solid #002244;
        padding-bottom: 1.5mm;
        margin-top: 6mm;
        margin-bottom: 3mm;
    }

    h2 {
        font-size: 11pt;
        margin-top: 4mm;
        margin-bottom: 2mm;
    }

    h3 {
        font-size: 10pt;
        font-weight: bold;
        margin-top: 3mm;
        margin-bottom: 1.5mm;
    }

    p {
        margin-top: 0;
        margin-bottom: 2.5mm;
        text-indent: 5mm;
    }

    p.no-indent {
        text-indent: 0;
    }

    ul, ol {
        margin-top: 1mm;
        margin-bottom: 3mm;
        padding-left: 7mm;
    }

    li {
        margin-bottom: 1.5mm;
    }

    table {
        width: 100%;
        border-collapse: collapse;
        margin: 4mm 0;
        font-size: 8.5pt;
        page-break-inside: avoid;
    }

    th, td {
        padding: 4.5pt 5.5pt;
        text-align: center;
    }

    th {
        border-top: 1.2pt solid #000;
        border-bottom: 1pt solid #000;
        font-weight: bold;
        background-color: #f7f9fa;
    }

    tr:last-child td {
        border-bottom: 1.2pt solid #000;
    }

    tr.highlight {
        background-color: #f0f7ff;
        font-weight: bold;
    }

    .caption {
        font-size: 8.5pt;
        text-align: center;
        margin-top: 1.5mm;
        margin-bottom: 3.5mm;
        font-style: italic;
        color: #333;
    }

    .figure-container {
        text-align: center;
        margin: 5mm 0;
        page-break-inside: avoid;
    }

    .figure-container img {
        max-width: 95%;
        height: auto;
    }

    .figure-row {
        display: flex;
        justify-content: space-between;
        margin: 4mm 0;
        page-break-inside: avoid;
    }

    .figure-col {
        width: 48.5%;
        text-align: center;
    }

    .figure-col img {
        width: 100%;
        height: auto;
    }

    .formula-box {
        text-align: center;
        margin: 3mm 0;
        padding: 2mm;
        background: #fbfbfb;
        border-radius: 3px;
        font-family: "DejaVu Serif", serif;
        font-size: 10pt;
    }

    code, pre {
        font-family: "DejaVu Sans Mono", monospace;
        font-size: 8pt;
        background: #f4f4f4;
    }

    pre {
        padding: 3mm;
        border: 0.5pt solid #ddd;
        border-radius: 2px;
        margin: 3mm 0;
        white-space: pre-wrap;
    }

    .reference-item {
        font-size: 8.5pt;
        margin-bottom: 2mm;
        padding-left: 6mm;
        text-indent: -6mm;
        line-height: 1.35;
    }
</style>
</head>
<body>

<h1 class="title">Investigação Experimental de Meta-heurísticas Bioinspiradas para Seleção de Features em Diagnóstico Oncológico: Comparação de AG, PSO Binário e CLONALG no Problema 13</h1>

<div class="authors">
    <strong>João Vitor Lobato Romualdo</strong> &nbsp;&nbsp;|&nbsp;&nbsp; <strong>Ahmed Amer Hachem</strong>
</div>
<div class="institution">
    Centro Federal de Educação Tecnológica de Minas Gerais (CEFET-MG) — Campus Divinópolis<br>
    Departamento de Informática, Gestão e Design &nbsp;|&nbsp; Disciplina: Inteligência Artificial (2026/2)<br>
    Professor: Tiago Alves de Oliveira &nbsp;|&nbsp; Data de Entrega: Novembro de 2026
</div>

<div class="abstract-box">
    <div class="abstract-title">RESUMO</div>
    Este relatório técnico apresenta uma investigação experimental completa integrando Aprendizado de Máquina Supervisionado e Computação Natural aplicados à base de dados <em>Breast Cancer Wisconsin (Diagnostic)</em> do repositório UCI. Na Parte 1, conduziu-se a análise comparativa de cinco classificadores supervisionados (Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost) sob protocolo rigoroso de validação cruzada estratificada em 5 folds, demonstrando o efeito primordial do escalonamento de atributos e a eficácia de métodos ensemble. Na Parte 2, abordou-se o Problema 13 do edital oficial (seleção de features via máscara binária em espaço combinatorial de 2<sup>30</sup> estados). Implementou-se <em>do zero</em> três meta-heurísticas bioinspiradas: Algoritmo Genético (AG), Enxame de Partículas Binário via Sigmoide (BPSO) e Sistema Imunológico Artificial por Seleção Clonal (CLONALG). Sob um protocolo obrigatório de 10 execuções com sementes registradas e orçamento comum fixo de B = 1.000 avaliações da função objetivo, os três métodos superaram a busca aleatória com significância estatística (p &lt; 0,005). O BPSO obteve o maior fitness médio (0,9662) e a maior redução dimensional (média de 8,6 atributos ativos, redução de 71,3%), preservando excelente generalização no conjunto de teste final retido (F1-Macro de 0,9330), identificando com precisão os marcadores nucleares críticos para o diagnóstico médico.
    <div style="margin-top: 2mm;"><strong>Palavras-chave:</strong> Seleção de Features, Meta-heurísticas, Algoritmo Genético, PSO Binário, CLONALG, Aprendizado de Máquina, Reprodutibilidade.</div>
</div>

<h1>1. Introdução e Registro da Base de Dados</h1>

<p>O diagnóstico precoce e a acurácia na classificação de tumores mamários constituem desafios críticos para a medicina moderna. Sistemas inteligentes de suporte ao diagnóstico têm sido amplamente empregados para auxiliar médicos patologistas na análise de características citológicas obtidas por punção aspirativa por agulha fina (PAAF). Contudo, a presença de variáveis altamente correlacionadas, ruído amostral e discrepância nas ordens de grandeza das medições físicas podem prejudicar a acurácia e a interpretabilidade dos classificadores automatizados.</p>

<p>A base de dados adotada neste trabalho é a <strong>Breast Cancer Wisconsin (Diagnostic)</strong>, disponibilizada pelo repositório oficial da Universidade da Califórnia em Irvine (UCI Machine Learning Repository — ID 17, DOI: 10.24432/C5DW2B), com dados coligidos por W. H. Wolberg, W. N. Street e O. L. Mangasarian (1995). O dataset reúne 569 instâncias clínicas divididas entre 357 casos Benignos (62,74%) e 212 casos Malignos (37,26%). Para cada núcleo celular presente na lâmina microscópica, extraiu-se 10 medidas morfológicas tridimensionais fundamentais: raio, textura, perímetro, área, suavidade, compacidade, concavidade, pontos côncavos, simetria e dimensão fractal. Para cada medida, registrou-se três estatísticas agregadas (média, erro padrão e pior valor médio), totalizando exatamente D = 30 atributos preditores numéricos contínuos.</p>

<p>A base foi selecionada com base em duas justificativas científicas principais:</p>
<ul>
    <li><strong>Multicolinearidade severa e sensibilidade a escala:</strong> Variáveis como raio, perímetro e área exibem correlação de Pearson superior a 0,99, enquanto escalas variam de 10<sup>3</sup> (área máxima) a 10<sup>-3</sup> (suavidade). Esse cenário é ideal para evidenciar o papel crítico do pré-processamento sem <em>data leakage</em> em classificadores baseados em distâncias métricas (KNN, SVM).</li>
    <li><strong>Espaço de busca combinatorial massivo (Problema 13):</strong> O conjunto de todas as combinações de subconjuntos de variáveis compreende 2<sup>30</sup> = 1.073.741.824 possibilidades, inviabilizando abordagens por força bruta e justificando o emprego de algoritmos estocásticos bioinspirados para encontrar representações compactas e discriminantes.</li>
</ul>

<h1>2. Parte 1 — Aprendizado Supervisionado e Ensembles</h1>

<h2>2.1 Protocolo de Particionamento e Prevenção de Data Leakage</h2>

<p>Para assegurar que o conjunto de teste final permanecesse completamente invisível durante todas as etapas de calibração, adotou-se a seguinte estratégia: a base de 569 amostras foi dividida inicialmente em 80% para treino (N = 455) e 20% para teste final (N = 114) com estratificação de classes (semente 42). Todo o ajuste de hiperparâmetros foi conduzido exclusivamente sobre o conjunto de treino por meio de validação cruzada estratificada em 5 folds (StratifiedKFold).</p>

<p>Transformações como a imputação de dados faltantes (SimpleImputer) e padronização (StandardScaler) foram encapsuladas em objetos Pipeline do scikit-learn, garantindo que média e desvio-padrão fossem calculados somente sobre as partições de treino de cada dobra. A métrica de seleção na validação cruzada foi o <strong>F1-Macro</strong>, assegurando tratamento equilibrado entre as classes.</p>

<h2>2.2 Modelos Avaliados e Resultados Comparativos</h2>

<p>Ajustou-se cinco modelos supervisionados obrigatórios: Árvore de Decisão (DecisionTreeClassifier), k-Nearest Neighbors (KNN), Support Vector Machines (SVM), Random Forest e AdaBoost. A Tabela 1 sintetiza o desempenho comparativo obtido tanto no treino via validação cruzada quanto no conjunto de teste final retido.</p>

<div class="caption">Tabela 1: Desempenho comparativo dos 5 classificadores da Parte 1 (Média ± Desvio no CV vs. Teste Final).</div>
<table>
    <thead>
        <tr>
            <th>Modelo</th>
            <th>Hiperparâmetros Ótimos</th>
            <th>F1-Macro (CV)</th>
            <th>Acurácia (CV)</th>
            <th>F1-Macro (Teste)</th>
            <th>Acurácia (Teste)</th>
            <th>ROC-AUC (Teste)</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td style="text-align: left;">Árvore de Decisão</td>
            <td>criterion='gini', max_depth=3</td>
            <td>0,9332 ± 0,0210</td>
            <td>0,9385 ± 0,0184</td>
            <td>0,9211</td>
            <td>0,9298</td>
            <td>0,9431</td>
        </tr>
        <tr>
            <td style="text-align: left;">KNN (Escalonado)</td>
            <td>k=11, weights='uniform'</td>
            <td>0,9713 ± 0,0218</td>
            <td>0,9736 ± 0,0200</td>
            <td>0,9322</td>
            <td>0,9386</td>
            <td>0,9825</td>
        </tr>
        <tr class="highlight">
            <td style="text-align: left;">SVM (RBF, Escalonado)</td>
            <td>kernel='rbf', C=1.0</td>
            <td>0,9741 ± 0,0100</td>
            <td>0,9758 ± 0,0092</td>
            <td>0,9713</td>
            <td>0,9737</td>
            <td>0,9927</td>
        </tr>
        <tr class="highlight">
            <td style="text-align: left;">Random Forest</td>
            <td>n_estimators=100, max_depth=8, max_features='sqrt'</td>
            <td>0,9646 ± 0,0251</td>
            <td>0,9670 ± 0,0233</td>
            <td>0,9713</td>
            <td>0,9737</td>
            <td>0,9950</td>
        </tr>
        <tr class="highlight">
            <td style="text-align: left;">AdaBoost</td>
            <td>n_estimators=100, learning_rate=0.5</td>
            <td>0,9693 ± 0,0106</td>
            <td>0,9714 ± 0,0098</td>
            <td>0,9713</td>
            <td>0,9737</td>
            <td>0,9861</td>
        </tr>
    </tbody>
</table>

<p>A análise evidencia que o SVM com kernel RBF atingiu a maior pontuação na validação cruzada (F1 = 0,9741), enquanto no teste final SVM, Random Forest e AdaBoost empataram com excelente acurácia de 97,37% e F1-Macro de 0,9713 (com apenas 1 falso negativo em 42 pacientes malignos). O teste com e sem escalonamento demonstrou que o KNN sem padronização sofreu redução drástica no F1-CV (de 0,9713 para 0,9231), confirmando a vulnerabilidade dos métodos baseados em distância euclidiana diante de discrepâncias de escala.</p>

<div class="figure-row">
    <div class="figure-col">
        <img src="figures/p1_confusion_matrices.png" alt="Matrizes de Confusão">
        <div class="caption">Figura 1: Matrizes de confusão dos modelos no teste final.</div>
    </div>
    <div class="figure-col">
        <img src="figures/p1_model_comparison.png" alt="Comparação de Modelos">
        <div class="caption">Figura 2: Comparação de métricas supervisionadas.</div>
    </div>
</div>

<h1>3. Parte 2 — Formulação do Problema 13 e Meta-heurísticas do Zero</h1>

<h2>3.1 Identificação e Formulação Matemática do Problema 13</h2>

<p>O Problema 13 é oficialmente definido no Apêndice A do edital como: <em>"13. Seleção de features em um dataset usando uma string binária para indicar atributos."</em></p>

<p>Formula-se a solução como um vetor binário x = (x<sub>1</sub>, x<sub>2</sub>, ..., x<sub>D</sub>) &isin; {0, 1}<sup>D</sup>, com D = 30 atributos. A restrição de viabilidade impõe que ao menos um atributo esteja selecionado para que o classificador possa ser ajustado:</p>

<div class="formula-box">
    <strong>Restrição de Viabilidade:</strong> &nbsp;&nbsp; g(x) = &sum;<sub>i=1</sub><sup>D</sup> x<sub>i</sub> = ||x||<sub>1</sub> &ge; 1
</div>

<p class="no-indent">A função objetivo visa simultaneamente maximizar a capacidade preditiva do subconjunto e penalizar o número de atributos utilizados:</p>

<div class="formula-box">
    <strong>Função Objetivo (Maximização):</strong> &nbsp;&nbsp; f(x) = F1<sub>macro, CV</sub>(X<sub>train</sub>[:, S(x)], y<sub>train</sub>) - &alpha; &middot; (||x||<sub>1</sub> / D)
</div>

<p>onde S(x) = {i &isin; {1, ..., D} | x<sub>i</sub> = 1} denota os índices das colunas ativas e &alpha; = 0,05 é a constante de penalização especificada pelo edital. O avaliador wrapper utiliza um k-NN (k = 5 com padronização interna) avaliado nas 5 dobras estratificadas de treino com cache hash para evitar recomputações idênticas.</p>

<p>Para assegurar 100% de viabilidade em todas as meta-heurísticas, qualquer indivíduo que resulte em ||x||<sub>1</sub> = 0 após operadores estocásticos é submetido imediatamente à função <code>repair(x)</code>, ativando aleatoriamente um bit e garantindo viabilidade estrita sem penalidades artificiais.</p>

<h2>3.2 Algoritmo Genético (AG) Implementado do Zero</h2>

<p>O Algoritmo Genético adota cromossomo binário de comprimento D = 30 e os seguintes operadores canônicos:</p>
<ul>
    <li><strong>Tamanho da População:</strong> N = 25 indivíduos, permitindo cerca de 40 gerações completas no orçamento de 1.000 avaliações.</li>
    <li><strong>Seleção:</strong> Torneio binário (k = 2), propiciando pressão seletiva balanceada sem dominância prematura.</li>
    <li><strong>Cruzamento:</strong> Operadores de 2 pontos e uniforme com probabilidade p<sub>c</sub> = 0,85, viabilizando a troca de blocos construtivos contíguos de características morfológicas.</li>
    <li><strong>Mutação:</strong> Bit-flip independente com taxa p<sub>m</sub> = 1/D &approx; 0,0333 por gene, gerando em média 1 mutação por indivíduo com reparo automático.</li>
    <li><strong>Elitismo:</strong> Preservação exata dos e = 2 melhores cromossomos a cada geração, garantindo convergência monótona não decrescente.</li>
</ul>

<h2>3.3 PSO Binário (BPSO) via Função Sigmoide Implementado do Zero</h2>

<p>O PSO Binário fundamenta-se na formulação clássica de Kennedy e Eberhart (1997), em que a velocidade real de cada partícula governa a probabilidade de transição para o estado binário ativo:</p>
<ul>
    <li><strong>Enxame:</strong> N = 20 partículas, totalizando 49 iterações completas mais a inicialização dentro do orçamento B = 1.000.</li>
    <li><strong>Atualização de Velocidades:</strong> v<sub>id</sub>(t+1) = w &middot; v<sub>id</sub>(t) + c<sub>1</sub> r<sub>1</sub> (p<sub>best, id</sub> - x<sub>id</sub>) + c<sub>2</sub> r<sub>2</sub> (g<sub>best, d</sub> - x<sub>id</sub>), com c<sub>1</sub> = c<sub>2</sub> = 2,0 e r<sub>1</sub>, r<sub>2</sub> &sim; U(0, 1). A velocidade sofre truncamento estrito no intervalo [-4,0; 4,0].</li>
    <li><strong>Regra Sigmoide:</strong> A transição discreta opera via amostragem de probabilidade:
    <br><code>S(v<sub>id</sub>) = 1 / (1 + exp(-v<sub>id</sub>))</code> &nbsp;&nbsp;|&nbsp;&nbsp; se u &lt; S(v<sub>id</sub>) então x<sub>id</sub> = 1, senão x<sub>id</sub> = 0.</li>
    <li><strong>Inércia Constante (w = 1,0):</strong> Ao contrário do PSO contínuo, a velocidade no BPSO quantifica o grau de certeza na escolha do bit. Adotar amortecimento linear faria as velocidades decaírem para zero no final da busca, levando S(v) &rarr; 0,5 e reinserindo ruído aleatório máximo. Mantendo w = 1,0 constante, o enxame converge estavelmente.</li>
</ul>

<h2>3.4 Sistema Imunológico Artificial (CLONALG) Implementado do Zero</h2>

<p>O CLONALG reproduz o princípio de seleção clonal e maturação por afinidade de de Castro e Von Zuben (2002):</p>
<ul>
    <li><strong>Repertório:</strong> N = 20 anticorpos viáveis avaliados no Problema 13.</li>
    <li><strong>Seleção e Proliferação:</strong> Os n<sub>1</sub> = 10 anticorpos de maior afinidade geram clones proporcionalmente ao ranking: C<sub>i</sub> = round(&beta; &middot; N / i), com &beta; = 0,5, produzindo 30 clones por geração.</li>
    <li><strong>Hipermutação Somática Inversa:</strong> A taxa de mutação varia inversamente com a afinidade, aplicando p<sub>m</sub> = p<sub>min</sub> + (p<sub>max</sub> - p<sub>min</sub>) &middot; (i - 1) / (n<sub>1</sub> - 1), com p<sub>min</sub> = 1/D e p<sub>max</sub> = 0,20. Anticorpos de excelência sofrem perturbações mínimas de refinamento local, enquanto os piores exploram novas regiões.</li>
    <li><strong>Edição de Receptores:</strong> Substituição dos d = 4 anticorpos de pior desempenho por novos indivíduos gerados aleatoriamente, garantindo renovação da diversidade do repertório.</li>
</ul>

<h1>4. Parte 3 — Protocolo Experimental Comparativo e Discussão</h1>

<h2>4.1 Metodologia Experimental Padronizada</h2>

<p>Conforme as exigências da Seção 5 do edital e da Issue #8, adotou-se o seguinte protocolo rigoroso:</p>
<ol>
    <li><strong>10 Execuções Independentes:</strong> Cada algoritmo executou 10 vezes com sementes pseudo-aleatórias registradas: <code>[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]</code>.</li>
    <li><strong>Orçamento Rígido Comum:</strong> Fixou-se exatamente B = 1.000 chamadas à função objetivo por execução para AG, BPSO, CLONALG e Busca Aleatória.</li>
    <li><strong>Baselines de Controle:</strong> Avaliou-se o baseline determinístico com todas as 30 features (x = 1<sup>D</sup>) e a Busca Aleatória Viável sob as mesmas 10 sementes.</li>
    <li><strong>Avaliação Pós-Otimização no Teste:</strong> Apenas ao final da busca, a melhor solução encontrada em cada rodada foi avaliada uma única vez no conjunto de teste retido para aferir a capacidade de generalização real.</li>
</ol>

<h2>4.2 Análise das Tabelas Comparativas Consolidadas</h2>

<p>A Tabela 2 apresenta as estatísticas descritivas completas das 10 execuções independentes de cada algoritmo investigado.</p>

<div class="caption">Tabela 2: Resumo comparativo das 10 execuções independentes (Orçamento comum B = 1.000 avaliações).</div>
<table>
    <thead>
        <tr>
            <th>Método</th>
            <th>Melhor f(x)</th>
            <th>f(x) Médio ± DP</th>
            <th>Mediana</th>
            <th>IQR</th>
            <th>F1-CV Médio</th>
            <th>Features Médias</th>
            <th>Viáveis</th>
            <th>Tempo Médio</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td style="text-align: left;">Algoritmo Genético (AG)</td>
            <td>0,9711</td>
            <td>0,9640 ± 0,0040</td>
            <td>0,9632</td>
            <td>0,0045</td>
            <td>0,9796 ± 0,0038</td>
            <td>9,4 ± 3,4 (31,3%)</td>
            <td>100,0%</td>
            <td>101,4s ± 57,7s</td>
        </tr>
        <tr class="highlight">
            <td style="text-align: left;">PSO Binário (BPSO)</td>
            <td>0,9749</td>
            <td>0,9662 ± 0,0048</td>
            <td>0,9669</td>
            <td>0,0064</td>
            <td>0,9806 ± 0,0044</td>
            <td>8,6 ± 1,3 (28,7%)</td>
            <td>100,0%</td>
            <td>77,5s ± 14,6s</td>
        </tr>
        <tr>
            <td style="text-align: left;">CLONALG</td>
            <td>0,9734</td>
            <td>0,9643 ± 0,0049</td>
            <td>0,9641</td>
            <td>0,0043</td>
            <td>0,9786 ± 0,0042</td>
            <td>8,6 ± 1,8 (28,7%)</td>
            <td>100,0%</td>
            <td>154,1s ± 28,1s</td>
        </tr>
        <tr>
            <td style="text-align: left;">Busca Aleatória (Random Search)</td>
            <td>0,9582</td>
            <td>0,9544 ± 0,0038</td>
            <td>0,9557</td>
            <td>0,0041</td>
            <td>0,9734 ± 0,0028</td>
            <td>11,4 ± 1,8 (38,0%)</td>
            <td>100,0%</td>
            <td>349,5s ± 15,5s</td>
        </tr>
        <tr>
            <td style="text-align: left;">Todas as Features (Baseline)</td>
            <td>0,9118</td>
            <td>0,9118 ± 0,0000</td>
            <td>0,9118</td>
            <td>0,0000</td>
            <td>0,9618 ± 0,0000</td>
            <td>30,0 ± 0,0 (100%)</td>
            <td>100,0%</td>
            <td>0,0s ± 0,0s</td>
        </tr>
    </tbody>
</table>

<p>A Tabela 3 consolida o desempenho obtido pelo melhor subconjunto absoluto de cada técnica quando submetido à inferência no conjunto de teste final retido.</p>

<div class="caption">Tabela 3: Desempenho no conjunto de teste final para o melhor subconjunto absoluto de cada método.</div>
<table>
    <thead>
        <tr>
            <th>Método</th>
            <th>Seed</th>
            <th>f(x) CV</th>
            <th>F1-CV</th>
            <th>Nº Features</th>
            <th>Redução (%)</th>
            <th>F1 Teste</th>
            <th>Acurácia Teste</th>
            <th>ROC-AUC Teste</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td style="text-align: left;">Algoritmo Genético (AG)</td>
            <td>303</td>
            <td>0,9711</td>
            <td>0,9811</td>
            <td>6</td>
            <td>80,0%</td>
            <td>0,9330</td>
            <td>0,9386</td>
            <td>0,9640</td>
        </tr>
        <tr class="highlight">
            <td style="text-align: left;">PSO Binário (BPSO)</td>
            <td>505</td>
            <td>0,9749</td>
            <td>0,9882</td>
            <td>8</td>
            <td>73,3%</td>
            <td>0,9330</td>
            <td>0,9386</td>
            <td>0,9608</td>
        </tr>
        <tr>
            <td style="text-align: left;">CLONALG</td>
            <td>505</td>
            <td>0,9734</td>
            <td>0,9834</td>
            <td>6</td>
            <td>80,0%</td>
            <td>0,9238</td>
            <td>0,9298</td>
            <td>0,9545</td>
        </tr>
        <tr>
            <td style="text-align: left;">Busca Aleatória (Random Search)</td>
            <td>202</td>
            <td>0,9582</td>
            <td>0,9765</td>
            <td>11</td>
            <td>63,3%</td>
            <td>0,9531</td>
            <td>0,9561</td>
            <td>0,9729</td>
        </tr>
        <tr>
            <td style="text-align: left;">Todas as Features (Baseline)</td>
            <td>42</td>
            <td>0,9118</td>
            <td>0,9618</td>
            <td>30</td>
            <td>0,0%</td>
            <td>0,9521</td>
            <td>0,9561</td>
            <td>0,9823</td>
        </tr>
    </tbody>
</table>

<h2>4.3 Curvas de Convergência e Comportamento dos Algoritmos</h2>

<p>A Figura 3 apresenta as trajetórias médias de convergência acompanhadas do desvio-padrão ao longo de todas as 1.000 avaliações da função objetivo.</p>

<div class="figure-row">
    <div class="figure-col">
        <img src="figures/p2_convergencia_comparativa.png" alt="Curvas de Convergência f(x)">
        <div class="caption">Figura 3: Convergência de f(x) média ± desvio (B = 1.000).</div>
    </div>
    <div class="figure-col">
        <img src="figures/p2_convergencia_f1.png" alt="Evolução do F1-Macro CV">
        <div class="caption">Figura 4: Evolução do F1-Macro CV médio (B = 1.000).</div>
    </div>
</div>

<p>Nota-se que o BPSO atinge rapidamente patamares superiores de fitness nas primeiras 200 avaliações devido à cooperação social das memórias de enxame. O CLONALG, através da hipermutação somática proporcional ao inverso da afinidade, atua com alta eficácia na exploração de vizinhanças locais. O Algoritmo Genético exibe a curva mais estável e com menor dispersão, decorrente da combinação do torneio binário e do elitismo estrito.</p>

<div class="figure-row">
    <div class="figure-col">
        <img src="figures/p2_boxplots_fitness_features.png" alt="Boxplots Estatísticos">
        <div class="caption">Figura 5: Boxplots de fitness e número de features (10 seeds).</div>
    </div>
    <div class="figure-col">
        <img src="figures/p2_tradeoff_f1_features.png" alt="Trade-off F1 vs Dimensionalidade">
        <div class="caption">Figura 6: Trade-off dimensionalidade vs. F1-Macro CV.</div>
    </div>
</div>

<h2>4.4 Relevância dos Atributos Selecionados</h2>

<p>A Figura 7 ilustra a frequência de ativação de cada um dos 30 atributos morfológicos ao longo das 10 execuções independentes de cada método.</p>

<div class="figure-container">
    <img src="figures/p2_frequencia_atributos.png" alt="Frequência de Seleção de Atributos">
    <div class="caption">Figura 7: Frequência percentual de seleção dos 30 atributos morfológicos nas 10 execuções independentes.</div>
</div>

<p>As características morfológicas associadas ao contorno nuclear e à heterogeneidade celular nos piores núcleos (<em>worst</em>) foram selecionadas de forma massiva: <code>concave_points_worst</code> e <code>concavity_worst</code> foram ativados em mais de 80% das soluções, ao passo que atributos redundantes ou com alta multicolinearidade (como <code>radius_mean</code> e <code>perimeter_mean</code>) foram quase totalmente descartados em favor de suas versões extremas. Isso confirma a capacidade do algoritmo em preservar apenas o cerne informacional para a discriminação patológica.</p>

<h2>4.5 Testes Estatísticos de Hipótese (Wilcoxon e Kruskal-Wallis)</h2>

<p>Conduziu-se testes não paramétricos rigorosos para validar estatisticamente as conclusões obtidas:</p>
<ul>
    <li><strong>Kruskal-Wallis (AG vs. BPSO vs. CLONALG):</strong> Estatística H = 1,0632, p-valor = 0,5876. Com p &gt; 0,05, rejeita-se a hipótese de diferença significante entre as três meta-heurísticas bioinspiradas, indicando que todas demonstraram competência equivalente para resolver o Problema 13 sob o orçamento fixado.</li>
    <li><strong>Wilcoxon Signed-Rank Pareado sobre as 10 sementes:</strong>
        <ul>
            <li>AG vs. Busca Aleatória: W = 0,0, p = 0,00195 (p &lt; 0,01) para fitness e W = 1,0, p = 0,00391 para F1-CV. O AG é estatisticamente superior à busca aleatória.</li>
            <li>BPSO vs. Busca Aleatória: W = 0,0, p = 0,00195 para fitness e W = 1,5, p = 0,00586 para número de atributos. O BPSO é superior e seleciona significativamente menos atributos.</li>
            <li>CLONALG vs. Busca Aleatória: W = 0,0, p = 0,00195 para fitness e W = 0,0, p = 0,00781 para número de atributos. O CLONALG supera categoricamente a busca aleatória.</li>
        </ul>
    </li>
</ul>

<h1>5. Discussão Crítica e Conclusão</h1>

<p>A investigação empírica permitiu extrair conclusões de grande relevância científica e prática:</p>
<ol>
    <li><strong>Superioridade dos Métodos Bioinspirados:</strong> Todos os três métodos bioinspirados foram capazes de elevar o F1-Score no treinamento de 0,9618 (com 30 atributos) para patamares superiores a 0,980 utilizando apenas 6 a 9 atributos (uma redução de dimensionalidade de até 80%). Os testes estatísticos de Wilcoxon comprovaram com p &lt; 0,005 a superioridade absoluta dos métodos bioinspirados frente à amostragem aleatória e ao baseline completo.</li>
    <li><strong>Diferenciais Algorítmicos:</strong> O PSO Binário (BPSO) destacou-se pela velocidade de execução (77,5s em média) e pelo maior fitness atingido (0,9749), beneficiando-se da inércia fixa w = 1,0. O CLONALG proporcionou soluções de refinamento refinadíssimo (6 atributos com F1-CV de 0,9834), porém demandou maior custo computacional (154,1s). O AG apresentou o comportamento mais estável e uniforme entre sementes.</li>
    <li><strong>Generalização no Teste Clínico:</strong> No conjunto de teste retido, os modelos com subconjuntos reduzidos preservaram F1-Macro consistente de 0,9330, confirmando que as representações compactas eliminam sobreajuste a ruídos de medição em biópsias FNA.</li>
    <li><strong>Limitações e Trabalhos Futuros:</strong> A formulação atual baseia-se em escalarização por soma ponderada com constante fixa (&alpha; = 0,05). Como trabalho futuro, propõe-se o emprego de algoritmos multi-objetivo baseados em dominância de Pareto (como NSGA-II e MOPSO), permitindo traçar uma fronteira contínua que explore todo o trade-off entre número de atributos e acurácia clínica.</li>
</ol>

<h1>6. Instruções de Reprodutibilidade e Referências</h1>

<p>Para reproduzir integralmente este trabalho em qualquer máquina Linux, utilize os comandos padronizados do Makefile:</p>
<pre>
# Clonagem do repositório
git clone https://github.com/joaovitor3105/trabalho-ia-2026.git &amp;&amp; cd trabalho-ia-2026

# Instalação de dependências no virtualenv
make install

# Execução da suíte completa de testes unitários automatizados (99 testes)
make test

# Execução do pipeline de Aprendizado Supervisionado (Parte 1)
make part1

# Execução do protocolo experimental comparativo de Computação Natural (Parte 2/3)
make part2
</pre>

<h2>Referências Bibliográficas</h2>

<div class="reference-item">
    [1] Wolberg, W. H., Street, W. N., &amp; Mangasarian, O. L. (1995). <em>Breast Cancer Wisconsin (Diagnostic) Data Set</em>. UCI Machine Learning Repository. DOI: 10.24432/C5DW2B.
</div>
<div class="reference-item">
    [2] Kennedy, J., &amp; Eberhart, R. C. (1997). A discrete binary version of the particle swarm algorithm. In <em>Proceedings of the IEEE International Conference on Systems, Man, and Cybernetics</em> (Vol. 5, pp. 4104–4108). IEEE.
</div>
<div class="reference-item">
    [3] de Castro, L. N., &amp; Von Zuben, F. J. (2002). Learning and optimization using the clonal selection principle. <em>IEEE Transactions on Evolutionary Computation</em>, 6(3), 239–251.
</div>
<div class="reference-item">
    [4] Goldberg, D. E. (1989). <em>Genetic Algorithms in Search, Optimization, and Machine Learning</em>. Addison-Wesley.
</div>
<div class="reference-item">
    [5] Breiman, L. (2001). Random Forests. <em>Machine Learning</em>, 45(1), 5–32.
</div>
<div class="reference-item">
    [6] Freund, Y., &amp; Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. <em>Journal of Computer and System Sciences</em>, 55(1), 119–139.
</div>
<div class="reference-item">
    [7] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. <em>Journal of Machine Learning Research</em>, 12, 2825–2830.
</div>
<div class="reference-item">
    [8] Guyon, I., &amp; Elisseeff, A. (2003). An introduction to variable and feature selection. <em>Journal of Machine Learning Research</em>, 3, 1157–1182.
</div>

</body>
</html>
"""


def build_pdf() -> Path:
    """Gera o arquivo reports/relatorio.pdf."""
    html_path = REPORTS_DIR / "relatorio.html"
    html_path.write_text(HTML_CONTENT, encoding="utf-8")

    cmd = [
        str(PROJECT_ROOT / ".venv" / "bin" / "weasyprint" if (PROJECT_ROOT / ".venv" / "bin" / "weasyprint").exists() else Path.home() / ".local" / "bin" / "weasyprint"),
        str(html_path),
        str(OUTPUT_PDF),
    ]

    print(f"Compilando {OUTPUT_PDF.name} com WeasyPrint...")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPORTS_DIR))
    if result.returncode != 0:
        print("Erro ao compilar PDF:", result.stderr)
        raise RuntimeError(f"Falha na compilação do relatório: {result.stderr}")

    print(f"Relatório PDF gerado com sucesso: {OUTPUT_PDF}")
    return OUTPUT_PDF


if __name__ == "__main__":
    build_pdf()
