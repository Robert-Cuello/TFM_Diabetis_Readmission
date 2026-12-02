# TFM — Predicció de la readmissió hospitalària

## Context i prioritats

Aquest repositori sosté un Treball Final de Màster en Ciència de Dades. L’objectiu és estimar el risc de readmissió en el moment de l’alta amb el conjunt de dades Diabetes 130-US Hospitals. L’autor del TFM ha de poder llegir, entendre, explicar i defensar la metodologia i la seva implementació. L’arquitectura ha de respondre a les necessitats de l’anàlisi acadèmica.

Les prioritats, en aquest ordre, són les següents.

1. Correcció científica i metodològica.
2. Comprensió i capacitat de justificar la implementació.
3. Reproductibilitat dels resultats.
4. Llegibilitat i simplicitat del codi.
5. Reutilització del codi quan estigui justificada.
6. Robustesa i sofisticació de l’arquitectura.

## Rigor metodològic

- Mantén el target multiclasse (`NO`, `<30` i `>30`) i tots els ingressos elegibles. Fes servir només informació disponible en el moment de l’alta.
- Conserva `patient_nbr` i `encounter_id` com a identificadors i exclou-los dels predictors. Si fas servir l’ordre d’`encounter_id` com a aproximació cronològica, documenta que la cronologia queda sense verificar.
- Tingues en compte la possible correlació entre ingressos d’un mateix pacient. Mantén separats train, validation i test i agrupa els ingressos per pacient tant en aquestes particions com en els folds de validació creuada. Reserva el test per a l’avaluació final.
- Evita les fuites d’informació. Ajusta cada transformació que aprèn de les dades només amb el train corresponent, inclòs el train de cada fold.
- Fes servir el GEE multinomial com a referència estadística i compara’l amb diversos algorismes d’aprenentatge automàtic. Avalua el rendiment per ingrés hospitalari. Preserva la comparabilitat dels models i la interpretació estadística correcta dels resultats.
- Conserva l’anàlisi descriptiva de la mida dels clústers i la readmissió. La verificació formal d’una possible mida informativa dels clústers (ICS) i la implementació del CWGEE queden fora de l’abast del TFM i es mantenen com a línies futures de recerca.
- Consulta [les decisions metodològiques](docs/methodological_decisions.md) abans de modificar la preparació de dades o el modelatge. Una refactorització ha de preservar aquestes decisions i els resultats existents, llevat que se’n demani un canvi explícit. Si detectes un possible error metodològic, informa’n i proposa qualsevol correcció per separat.

## Criteris de programació

- Escriu codi explícit i seqüencial, amb noms descriptius per a variables i funcions. Utilitza directament els noms de les columnes quan facilitin la lectura. Prioritza una seqüència clara d’operacions encara que ocupi més línies.
- Fes servir preferentment les funcionalitats estàndard de Pandas, NumPy, SciPy, scikit-learn i les llibreries estadístiques necessàries. Conserva components com `Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `SimpleImputer` i `StratifiedGroupKFold` quan siguin metodològicament adequats.
- Prefereix funcions normals. Reserva les classes personalitzades per a una necessitat funcional concreta, com ara la compatibilitat amb els pipelines de scikit-learn durant la validació creuada. Justifica’n l’ús i mantén-les senzilles.
- Evita les capes d’abstracció, l’herència i els patrons avançats prescindibles. Escriu directament les operacions trivials i generalitza el codi quan hi hagi una necessitat concreta.
- Centralitza les configuracions metodològiques que cal compartir, com els predictors, les llavors i els llindars. Fes servir els comentaris per explicar el motiu de les decisions, especialment les metodològiques. Afegeix docstrings, anotacions de tipus i estructures més elaborades quan aportin un benefici clar.

## Estructura del repositori

### `notebooks/`

Els notebooks són el relat de la investigació i han de permetre seguir-la de principi a fi. Presenta les fases en ordre lògic, amb les decisions i les seves justificacions, les transformacions principals, les taules i figures necessàries i els resultats. Redacta les interpretacions científiques preferentment en cel·les Markdown. Mantén les transformacions senzilles explícites al notebook quan això faciliti entendre l’anàlisi. Si importes funcions, mantén visibles les decisions metodològiques i la seqüència de l’anàlisi.

### `src/`

Incorpora progressivament un script executable per a cada fase principal. En conjunt, els scripts han de poder reproduir l’anàlisi completa sense executar els notebooks i generar els datasets processats, els models, les mètriques, les taules i les figures necessàries.

La transparència metodològica i la llegibilitat dels notebooks tenen prioritat sobre evitar duplicacions. Es pot mantenir codi equivalent al notebook i a l’script quan això permet seguir millor l’anàlisi. Quan hi hagi dues implementacions, conserva i verifica l’equivalència dels resultats. Comparteix funcions quan resolguin operacions complexes o repetitives, o quan ajudin a garantir la consistència metodològica entre models.

Agrupa les funcions compartides per finalitat. Els noms `utils_data.py`, `utils_eda.py`, `utils_modeling.py` i `model_evaluation.py` són orientatius. Crea fitxers i subdivisions només quan estiguin justificats.

### `tests/`

Organitza els tests i les comprovacions programàtiques per fase o tipus d’operació. Prioritza tests independents amb noms descriptius, dades sintètiques petites i fàcils d’inspeccionar, i comprovacions explícites amb `assert` i les eines estàndard de pytest. Fes servir dades reals quan la comprovació ho requereixi.

Distingeix els tests unitaris ràpids de les comprovacions completes d’integració i reproductibilitat. Reserva els reajustos costosos per a aquestes últimes quan siguin necessaris. Evita extreure i executar cel·les dels notebooks dinàmicament, duplicar comprovacions o afegir infraestructura de tests sense una necessitat clara.

## Comprovacions i diagnòstics

Situa les comprovacions programàtiques als tests de la fase corresponent. Conserva en el flux d’execució les validacions imprescindibles per detectar pacients compartits entre particions, desalineacions entre predictors, targets, identificadors o prediccions, matrius inadequades per a l’ajust, problemes de convergència i probabilitats invàlides.

Mantén als notebooks els diagnòstics amb interès científic o metodològic, encara que la seva implementació també es comprovi amb tests. Repeteix una comprovació exhaustiva d’una fase anterior només si hi ha una justificació concreta.

## Reproductibilitat

- Documenta al README l’ordre d’execució dels scripts. Registra les versions de les dependències i la configuració metodològica, fixa les llavors aleatòries i conserva els manifests de particions.
- Desa els preprocessadors i els models quan calgui per reproduir els resultats. Verifica la reproductibilitat amb tests i comprovacions d’equivalència.
- Fes servir mecanismes senzills per exportar i carregar artefactes. Reserva la serialització complexa, la publicació atòmica, la verificació criptogràfica exhaustiva i la gestió d’errors elaborada per a necessitats justificades pels objectius del TFM.

## Forma de treball

- Divideix els canvis importants en fases amb un abast clar i explica les modificacions proposades abans d’aplicar-les. Preserva el codi existent quan sigui viable i limita els canvis a les parts necessàries per a la tasca actual.
- Executa les comprovacions pertinents després de cada fase. Informa dels fitxers modificats, les decisions preses, els tests executats, les comprovacions d’equivalència i les limitacions o qüestions pendents. Dona per verificat només allò que hagis comprovat.
