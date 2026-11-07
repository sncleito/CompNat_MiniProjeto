# robust-ap

Alocação robusta com pares proibidos incertos: algoritmos evolucionários, baselines e modelos exatos (RSOME + HiGHS).

## Instalação

    pip install -r requirements.txt

## Uso

    make test                                   # testes
    make pilot JOBS=4                           # grade pequena, 3 sementes, tabelas e figuras
    make instances && make main JOBS=8          # grade principal (caso disjunto)
    make overlap JOBS=8                         # extensão (eventos sobrepostos)
    make tuning-list && make tune-ga            # ajuste com irace (requer R + irace)

Uma execução avulsa:

    python3 -m rap.cli run --instance data/instances/syn_n50_K10_G3_a3_dis_i0.npz --method ga --seed 1 --budget 5

Métodos: nominal, strict, averaged, milp, safe, random, ga, nested, decoder, coevo.
Resultados em `results/raw/<set>.jsonl`, tabelas em `results/tables`, figuras em `results/figs`.
