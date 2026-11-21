| Modelo | Escalonamento | Melhor configuração (CV) | CV Acurácia | CV Precisão Macro | CV Revocação Macro | CV F1 Macro | CV ROC-AUC | Teste Acurácia | Teste Precisão Macro | Teste Revocação Macro | Teste F1 Macro | Teste ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KNN | Com escalonamento ✔ | n_neighbors=3 | 0.9736 ± 0.0200 | 0.9783 ± 0.0180 | 0.9659 ± 0.0246 | 0.9713 ± 0.0218 | 0.9887 ± 0.0146 | 0.9386 | 0.9475 | 0.9216 | 0.9322 | 0.9825 |
| KNN | Sem escalonamento | n_neighbors=7 | 0.9385 ± 0.0276 | 0.9406 ± 0.0325 | 0.9283 ± 0.0282 | 0.9335 ± 0.0296 | 0.9591 ± 0.0170 | 0.9123 | 0.9290 | 0.8859 | 0.9013 | 0.9773 |
| SVM | Com escalonamento ✔ | C=10.0, kernel=rbf | 0.9758 ± 0.0092 | 0.9753 ± 0.0083 | 0.9736 ± 0.0130 | 0.9741 ± 0.0100 | 0.9935 ± 0.0066 | 0.9737 | 0.9800 | 0.9643 | 0.9713 | 0.9927 |
| SVM | Sem escalonamento | C=10.0, kernel=linear | 0.9714 ± 0.0060 | 0.9736 ± 0.0074 | 0.9665 ± 0.0112 | 0.9692 ± 0.0066 | 0.9916 ± 0.0092 | 0.9298 | 0.9342 | 0.9147 | 0.9230 | 0.9907 |
