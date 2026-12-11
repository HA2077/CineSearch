# CineSearch Evaluation Results

- Catalog: 1999 documents
- Queries: 25 (10 direct, 10 mismatch, 5 Egyptian)
- Judgments: one primary relevant document per query
- Cutoffs: Precision@10, Recall@10 and Precision@5

## Macro-averaged results

| Model | Setup | P@10 | R@10 | P@5 |
| :--- | :--- | ---: | ---: | ---: |
| BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| TF-IDF | Setup 3: Field Weighting + Expansion | 0.0960 | 0.9600 | 0.1920 |

## Per-category Precision@10

| Model | Setup | Direct | Mismatch | Egyptian |
| :--- | :--- | ---: | ---: | ---: |
| BM25 | Setup 1: Baseline | 0.1000 | 0.1000 | 0.1000 |
| BM25 | Setup 2: Synonym Expansion | 0.1000 | 0.1000 | 0.1000 |
| BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 0.1000 | 0.1000 |
| TF-IDF | Setup 1: Baseline | 0.1000 | 0.1000 | 0.1000 |
| TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 0.1000 | 0.1000 |
| TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 0.0900 | 0.1000 |

## Top improvements (Setup 1 to Setup 3)

| Query | Category | Model | Baseline P@10 | Setup 3 P@10 | Delta |
| :--- | :--- | :--- | ---: | ---: | ---: |
| _none_ | | | | | |

## Failure cases (no relevant document in the top 5)

| Query | Category | Model | Setup | Top 5 retrieved |
| :--- | :--- | :--- | :--- | :--- |
| Q12 | mismatch | TF-IDF | Setup 3: Field Weighting + Expansion | 1759, 1793, 1839, 1586, 1155 |

## Per-query metrics

| Query | Text | Category | Model | Setup | P@10 | R@10 | P@5 |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| Q01 | chemistry teacher diagnosed with cancer starts making methamphetamine to provide for his family | direct | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q02 | thief who infiltrates subconscious to steal corporate secrets is tasked with planting an idea | direct | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q03 | explorers use a wormhole to travel vast distances in space and save humanity | direct | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q04 | Batman and Harvey Dent battle the Joker's reign of chaos in Gotham | direct | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q05 | aging mafia patriarch barely survives assassination and his youngest son takes revenge | direct | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q06 | hit men, a boxer, and a gangster's wife in interlocking Los Angeles crime stories | direct | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q07 | computer hacker joins underground insurgents fighting machines that rule Earth | direct | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q08 | insomniac and soap salesman start an underground fight club | direct | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q09 | young woman boards ocean liner and falls in love before it sinks | direct | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q10 | banker wrongfully imprisoned at Shawshank earns inmates' respect through hope | direct | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q11 | New Mexico schoolteacher with a terminal diagnosis enters the criminal underworld to leave his family financially secure | mismatch | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q12 | a man who steals corporate secrets from sleeping minds is offered a chance to plant a thought in a rival heir | mismatch | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q13 | a former pilot turned farmer leaves his children to cross a rift in space-time and find a new home for humanity | mismatch | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q14 | a caped vigilante and the city's district attorney are pushed toward chaos by a sadistic clown | mismatch | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q15 | reluctant youngest son takes over the family mafia business after an attempt on his father's life | mismatch | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q16 | two philosophical assassins, a fading boxer and a mobster's wife cross paths in nonlinear Los Angeles vignettes | mismatch | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q17 | programmer discovers civilization is a simulated construct and joins a rebellion against machines | mismatch | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q18 | office worker with insomnia and a soap vendor create a secret bare-knuckle therapy group | mismatch | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q19 | working-class drifter wins a steerage ticket on a luxury liner and romances a wealthy engaged woman | mismatch | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q20 | a quiet accountant framed for murder survives decades behind bars and eventually escapes | mismatch | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q21 | newspaper seller at Cairo train station becomes obsessed with a woman who sells drinks | egyptian | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q22 | detainees from opposing political sides are trapped together in a police truck during Cairo unrest | egyptian | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q23 | residents of an aging Cairo apartment building navigate corruption, sexuality and fundamentalism | egyptian | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q24 | a young imam has a crisis after Michael Jackson dies | egyptian | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q25 | two notorious sisters terrorize women and mastermind dozens of deaths in twentieth century Egypt | egyptian | BM25 | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q01 | chemistry teacher diagnosed with cancer starts making methamphetamine to provide for his family | direct | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q02 | thief who infiltrates subconscious to steal corporate secrets is tasked with planting an idea | direct | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q03 | explorers use a wormhole to travel vast distances in space and save humanity | direct | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q04 | Batman and Harvey Dent battle the Joker's reign of chaos in Gotham | direct | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q05 | aging mafia patriarch barely survives assassination and his youngest son takes revenge | direct | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q06 | hit men, a boxer, and a gangster's wife in interlocking Los Angeles crime stories | direct | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q07 | computer hacker joins underground insurgents fighting machines that rule Earth | direct | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q08 | insomniac and soap salesman start an underground fight club | direct | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q09 | young woman boards ocean liner and falls in love before it sinks | direct | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q10 | banker wrongfully imprisoned at Shawshank earns inmates' respect through hope | direct | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q11 | New Mexico schoolteacher with a terminal diagnosis enters the criminal underworld to leave his family financially secure | mismatch | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q12 | a man who steals corporate secrets from sleeping minds is offered a chance to plant a thought in a rival heir | mismatch | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q13 | a former pilot turned farmer leaves his children to cross a rift in space-time and find a new home for humanity | mismatch | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q14 | a caped vigilante and the city's district attorney are pushed toward chaos by a sadistic clown | mismatch | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q15 | reluctant youngest son takes over the family mafia business after an attempt on his father's life | mismatch | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q16 | two philosophical assassins, a fading boxer and a mobster's wife cross paths in nonlinear Los Angeles vignettes | mismatch | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q17 | programmer discovers civilization is a simulated construct and joins a rebellion against machines | mismatch | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q18 | office worker with insomnia and a soap vendor create a secret bare-knuckle therapy group | mismatch | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q19 | working-class drifter wins a steerage ticket on a luxury liner and romances a wealthy engaged woman | mismatch | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q20 | a quiet accountant framed for murder survives decades behind bars and eventually escapes | mismatch | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q21 | newspaper seller at Cairo train station becomes obsessed with a woman who sells drinks | egyptian | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q22 | detainees from opposing political sides are trapped together in a police truck during Cairo unrest | egyptian | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q23 | residents of an aging Cairo apartment building navigate corruption, sexuality and fundamentalism | egyptian | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q24 | a young imam has a crisis after Michael Jackson dies | egyptian | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q25 | two notorious sisters terrorize women and mastermind dozens of deaths in twentieth century Egypt | egyptian | BM25 | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q01 | chemistry teacher diagnosed with cancer starts making methamphetamine to provide for his family | direct | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q02 | thief who infiltrates subconscious to steal corporate secrets is tasked with planting an idea | direct | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q03 | explorers use a wormhole to travel vast distances in space and save humanity | direct | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q04 | Batman and Harvey Dent battle the Joker's reign of chaos in Gotham | direct | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q05 | aging mafia patriarch barely survives assassination and his youngest son takes revenge | direct | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q06 | hit men, a boxer, and a gangster's wife in interlocking Los Angeles crime stories | direct | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q07 | computer hacker joins underground insurgents fighting machines that rule Earth | direct | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q08 | insomniac and soap salesman start an underground fight club | direct | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q09 | young woman boards ocean liner and falls in love before it sinks | direct | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q10 | banker wrongfully imprisoned at Shawshank earns inmates' respect through hope | direct | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q11 | New Mexico schoolteacher with a terminal diagnosis enters the criminal underworld to leave his family financially secure | mismatch | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q12 | a man who steals corporate secrets from sleeping minds is offered a chance to plant a thought in a rival heir | mismatch | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q13 | a former pilot turned farmer leaves his children to cross a rift in space-time and find a new home for humanity | mismatch | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q14 | a caped vigilante and the city's district attorney are pushed toward chaos by a sadistic clown | mismatch | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q15 | reluctant youngest son takes over the family mafia business after an attempt on his father's life | mismatch | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q16 | two philosophical assassins, a fading boxer and a mobster's wife cross paths in nonlinear Los Angeles vignettes | mismatch | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q17 | programmer discovers civilization is a simulated construct and joins a rebellion against machines | mismatch | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q18 | office worker with insomnia and a soap vendor create a secret bare-knuckle therapy group | mismatch | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q19 | working-class drifter wins a steerage ticket on a luxury liner and romances a wealthy engaged woman | mismatch | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q20 | a quiet accountant framed for murder survives decades behind bars and eventually escapes | mismatch | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q21 | newspaper seller at Cairo train station becomes obsessed with a woman who sells drinks | egyptian | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q22 | detainees from opposing political sides are trapped together in a police truck during Cairo unrest | egyptian | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q23 | residents of an aging Cairo apartment building navigate corruption, sexuality and fundamentalism | egyptian | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q24 | a young imam has a crisis after Michael Jackson dies | egyptian | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q25 | two notorious sisters terrorize women and mastermind dozens of deaths in twentieth century Egypt | egyptian | BM25 | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q01 | chemistry teacher diagnosed with cancer starts making methamphetamine to provide for his family | direct | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q02 | thief who infiltrates subconscious to steal corporate secrets is tasked with planting an idea | direct | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q03 | explorers use a wormhole to travel vast distances in space and save humanity | direct | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q04 | Batman and Harvey Dent battle the Joker's reign of chaos in Gotham | direct | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q05 | aging mafia patriarch barely survives assassination and his youngest son takes revenge | direct | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q06 | hit men, a boxer, and a gangster's wife in interlocking Los Angeles crime stories | direct | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q07 | computer hacker joins underground insurgents fighting machines that rule Earth | direct | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q08 | insomniac and soap salesman start an underground fight club | direct | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q09 | young woman boards ocean liner and falls in love before it sinks | direct | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q10 | banker wrongfully imprisoned at Shawshank earns inmates' respect through hope | direct | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q11 | New Mexico schoolteacher with a terminal diagnosis enters the criminal underworld to leave his family financially secure | mismatch | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q12 | a man who steals corporate secrets from sleeping minds is offered a chance to plant a thought in a rival heir | mismatch | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q13 | a former pilot turned farmer leaves his children to cross a rift in space-time and find a new home for humanity | mismatch | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q14 | a caped vigilante and the city's district attorney are pushed toward chaos by a sadistic clown | mismatch | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q15 | reluctant youngest son takes over the family mafia business after an attempt on his father's life | mismatch | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q16 | two philosophical assassins, a fading boxer and a mobster's wife cross paths in nonlinear Los Angeles vignettes | mismatch | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q17 | programmer discovers civilization is a simulated construct and joins a rebellion against machines | mismatch | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q18 | office worker with insomnia and a soap vendor create a secret bare-knuckle therapy group | mismatch | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q19 | working-class drifter wins a steerage ticket on a luxury liner and romances a wealthy engaged woman | mismatch | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q20 | a quiet accountant framed for murder survives decades behind bars and eventually escapes | mismatch | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q21 | newspaper seller at Cairo train station becomes obsessed with a woman who sells drinks | egyptian | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q22 | detainees from opposing political sides are trapped together in a police truck during Cairo unrest | egyptian | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q23 | residents of an aging Cairo apartment building navigate corruption, sexuality and fundamentalism | egyptian | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q24 | a young imam has a crisis after Michael Jackson dies | egyptian | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q25 | two notorious sisters terrorize women and mastermind dozens of deaths in twentieth century Egypt | egyptian | TF-IDF | Setup 1: Baseline | 0.1000 | 1.0000 | 0.2000 |
| Q01 | chemistry teacher diagnosed with cancer starts making methamphetamine to provide for his family | direct | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q02 | thief who infiltrates subconscious to steal corporate secrets is tasked with planting an idea | direct | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q03 | explorers use a wormhole to travel vast distances in space and save humanity | direct | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q04 | Batman and Harvey Dent battle the Joker's reign of chaos in Gotham | direct | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q05 | aging mafia patriarch barely survives assassination and his youngest son takes revenge | direct | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q06 | hit men, a boxer, and a gangster's wife in interlocking Los Angeles crime stories | direct | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q07 | computer hacker joins underground insurgents fighting machines that rule Earth | direct | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q08 | insomniac and soap salesman start an underground fight club | direct | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q09 | young woman boards ocean liner and falls in love before it sinks | direct | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q10 | banker wrongfully imprisoned at Shawshank earns inmates' respect through hope | direct | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q11 | New Mexico schoolteacher with a terminal diagnosis enters the criminal underworld to leave his family financially secure | mismatch | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q12 | a man who steals corporate secrets from sleeping minds is offered a chance to plant a thought in a rival heir | mismatch | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q13 | a former pilot turned farmer leaves his children to cross a rift in space-time and find a new home for humanity | mismatch | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q14 | a caped vigilante and the city's district attorney are pushed toward chaos by a sadistic clown | mismatch | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q15 | reluctant youngest son takes over the family mafia business after an attempt on his father's life | mismatch | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q16 | two philosophical assassins, a fading boxer and a mobster's wife cross paths in nonlinear Los Angeles vignettes | mismatch | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q17 | programmer discovers civilization is a simulated construct and joins a rebellion against machines | mismatch | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q18 | office worker with insomnia and a soap vendor create a secret bare-knuckle therapy group | mismatch | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q19 | working-class drifter wins a steerage ticket on a luxury liner and romances a wealthy engaged woman | mismatch | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q20 | a quiet accountant framed for murder survives decades behind bars and eventually escapes | mismatch | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q21 | newspaper seller at Cairo train station becomes obsessed with a woman who sells drinks | egyptian | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q22 | detainees from opposing political sides are trapped together in a police truck during Cairo unrest | egyptian | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q23 | residents of an aging Cairo apartment building navigate corruption, sexuality and fundamentalism | egyptian | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q24 | a young imam has a crisis after Michael Jackson dies | egyptian | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q25 | two notorious sisters terrorize women and mastermind dozens of deaths in twentieth century Egypt | egyptian | TF-IDF | Setup 2: Synonym Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q01 | chemistry teacher diagnosed with cancer starts making methamphetamine to provide for his family | direct | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q02 | thief who infiltrates subconscious to steal corporate secrets is tasked with planting an idea | direct | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q03 | explorers use a wormhole to travel vast distances in space and save humanity | direct | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q04 | Batman and Harvey Dent battle the Joker's reign of chaos in Gotham | direct | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q05 | aging mafia patriarch barely survives assassination and his youngest son takes revenge | direct | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q06 | hit men, a boxer, and a gangster's wife in interlocking Los Angeles crime stories | direct | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q07 | computer hacker joins underground insurgents fighting machines that rule Earth | direct | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q08 | insomniac and soap salesman start an underground fight club | direct | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q09 | young woman boards ocean liner and falls in love before it sinks | direct | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q10 | banker wrongfully imprisoned at Shawshank earns inmates' respect through hope | direct | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q11 | New Mexico schoolteacher with a terminal diagnosis enters the criminal underworld to leave his family financially secure | mismatch | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q12 | a man who steals corporate secrets from sleeping minds is offered a chance to plant a thought in a rival heir | mismatch | TF-IDF | Setup 3: Field Weighting + Expansion | 0.0000 | 0.0000 | 0.0000 |
| Q13 | a former pilot turned farmer leaves his children to cross a rift in space-time and find a new home for humanity | mismatch | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q14 | a caped vigilante and the city's district attorney are pushed toward chaos by a sadistic clown | mismatch | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q15 | reluctant youngest son takes over the family mafia business after an attempt on his father's life | mismatch | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q16 | two philosophical assassins, a fading boxer and a mobster's wife cross paths in nonlinear Los Angeles vignettes | mismatch | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q17 | programmer discovers civilization is a simulated construct and joins a rebellion against machines | mismatch | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q18 | office worker with insomnia and a soap vendor create a secret bare-knuckle therapy group | mismatch | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q19 | working-class drifter wins a steerage ticket on a luxury liner and romances a wealthy engaged woman | mismatch | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q20 | a quiet accountant framed for murder survives decades behind bars and eventually escapes | mismatch | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q21 | newspaper seller at Cairo train station becomes obsessed with a woman who sells drinks | egyptian | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q22 | detainees from opposing political sides are trapped together in a police truck during Cairo unrest | egyptian | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q23 | residents of an aging Cairo apartment building navigate corruption, sexuality and fundamentalism | egyptian | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q24 | a young imam has a crisis after Michael Jackson dies | egyptian | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
| Q25 | two notorious sisters terrorize women and mastermind dozens of deaths in twentieth century Egypt | egyptian | TF-IDF | Setup 3: Field Weighting + Expansion | 0.1000 | 1.0000 | 0.2000 |
