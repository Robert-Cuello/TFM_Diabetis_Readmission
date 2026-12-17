# Decisions metodològiques del TFM

## 1. Objectiu i variable resposta

L’objectiu és estimar el risc de readmissió hospitalària al moment de l’alta amb el conjunt de dades *Diabetes 130-US Hospitals*. Per a cada alta elegible es prediuen tres probabilitats a partir de la informació disponible en aquell moment. La variable resposta `readmitted` és multiclasse nominal.

| Codi | Etiqueta | Interpretació |
| --- | --- | --- |
| 0 | `NO` | Absència de readmissió registrada al conjunt de dades. |
| 1 | `<30` | Readmissió en menys de 30 dies. La probabilitat d’aquesta classe és la de més interès clínic. |
| 2 | `>30` | Readmissió després de 30 dies, segons la categoria registrada. |

## 2. Cohort i unitat d’anàlisi

Es conserven **99.343 ingressos elegibles de 69.990 pacients**. S’exclouen 2.423 episodis que acaben en defunció o en alta a cures pal·liatives (*hospice*), identificats pels codis 11, 13, 14, 19, 20 i 21 de `discharge_disposition_id`. La defunció impedeix una readmissió posterior i l’alta a *hospice* respon a objectius assistencials diferents. Barrejar aquests episodis amb les altres altes sense readmissió registrada distorsionaria la interpretació del risc en la població d’interès. Aquest criteri coincideix amb una de les exclusions de l’estudi de referència. [Preparació de dades](../notebooks/01_Data_Preparation.ipynb) · [Strack et al. (2014)](https://doi.org/10.1155/2014/781670)

Cada ingrés elegible genera **una nova ocasió de predicció**. L’estat clínic, el tractament i la informació disponible a l’alta poden variar entre episodis d’un mateix pacient. Conservar només el primer ingrés elegible segons l’identificador exclouria 29.353 episodis, el 29,5% de la cohort, i canviaria la població sobre la qual s’estima el risc. Aquesta cohort d’un ingrés per pacient es manté com a referència descriptiva a l’EDA i es construeix prenent l’ingrés elegible amb el menor `encounter_id` de cada pacient.

`patient_nbr` agrupa els ingressos del mateix pacient i `encounter_id` identifica cada episodi. Tots dos es conserven com a metadades i queden fora dels predictors. Els episodis d’un pacient poden estar correlacionats perquè comparteixen característiques i antecedents. Aquesta dependència motiva l’agrupació per pacient tant en la partició de les dades com en l’ajust de les equacions d’estimació generalitzades (GEE). L’ordre d’`encounter_id` dona una posició aproximada dins del pacient. La cronologia i els intervals reals entre ingressos són desconeguts, de manera que aquest ordre es fa servir per definir posicions i no per construir predictors longitudinals.

## 3. Preparació, exploració i predictors

### 3.1 Representació de la informació clínica

- **Edat.** Cada franja de deu anys es representa pel seu punt mitjà. Això permet incorporar l’edat com a variable numèrica i interpretar-ne el coeficient en models lineals, amb la precisió limitada de la franja original.
- **Diagnòstics.** Es conserven per separat `diag_1`, `diag_2` i `diag_3` perquè cada posició pot aportar informació diferent. S’aplica a totes tres un mapatge fix de famílies diagnòstiques basat en Strack et al. Els codis numèrics es comparen per la categoria de tres dígits. `Missing` representa un diagnòstic absent i `Other` inclou codis fora de les famílies definides, entre els quals hi ha els codis E i V. L’agrupació redueix la cardinalitat i es determina pel codi ICD-9, independentment de la freqüència a la mostra.
- **Especialitat i raça.** La preparació inicial identifica els absents amb `Missing`. En particular, l’absència d’especialitat pot aportar informació sobre la via d’ingrés o el procés de registre. L’agrupació d’especialitats segons el seu suport es fa més endavant, amb les dades d’entrenament.
- **Medicació.** En els fàrmacs orals, les categories poc freqüents `Up` i `Down` s’unifiquen en `Change` i es mantenen `No` i `Steady`. Es resumeix el tractament oral amb `oral_med_count`, el nombre de columnes de medicació oral registrades com a `Steady` o `Change`, i `total_changes`, el nombre de columnes de medicació oral registrades com a `Change`. Els absents queden fora dels recomptes. La insulina es representa a part i conserva `No`, `Steady`, `Up` i `Down`, perquè els dos sentits del canvi de dosi hi tenen més suport.
- **Laboratori.** Es fan servir les categories originals d’`A1Cresult` i `max_glu_serum`. Conserven tant el nivell del resultat com la categoria literal `None`, que vol dir que el resultat no està disponible al conjunt de dades. Es desconeix si la prova es va arribar a fer. Les representacions derivades de disponibilitat, nivell i resultat elevat es conserven al CSV base per a l’EDA.

### 3.2 Abast de l’anàlisi exploratòria

L’anàlisi exploratòria de dades (EDA) descriu la cohort completa, el subconjunt d’un ingrés per pacient i els episodis addicionals. La cohort completa inclou els altres dos conjunts i un mateix pacient pot aparèixer en tots dos subconjunts. Les comparacions de proporcions de readmissió, les comparacions de predictors per classe i les associacions entre predictors, com ara la correlació de Spearman i la V de Cramér, són descriptives. Una inferència a partir d’aquestes comparacions requeriria tenir en compte l’agrupació dels ingressos per pacient.

La mida del clúster és el nombre d’ingressos elegibles del pacient durant la finestra del conjunt de dades. Les proporcions de readmissió per mida es calculen sobre els ingressos de cada mida, mentre que la distribució de pacients per mida compta cada pacient una vegada. La mida s’utilitza només per descriure la cohort, ja que pot incloure ingressos posteriors a l’alta que es vol avaluar. [Anàlisi exploratòria](../notebooks/02_Exploratory_Data_Analysis.ipynb)

### 3.3 Selecció inicial de 25 predictors

La selecció del 03 és el punt de partida dels GEE i dels futurs experiments. Els estudis posteriors poden avaluar altres conjunts de predictors. La taula agrupa les variables per domini i distingeix els 11 predictors numèrics, els 3 binaris i els 11 categòrics. [Preprocessament](../notebooks/03_Preprocessing.ipynb)

| Domini | Numèrics | Binaris | Categòrics |
| --- | --- | --- | --- |
| Demografia | `age` | `gender` | `race` |
| Ús de serveis | `number_outpatient`, `number_emergency`, `number_inpatient` | — | — |
| Ingrés i alta | `time_in_hospital` | — | `admission_type_id`, `admission_source_id`, `discharge_disposition_id`, `medical_specialty` |
| Diagnòstics | `number_diagnoses` | — | `diag_1`, `diag_2`, `diag_3` |
| Procediments i laboratori | `num_lab_procedures`, `num_procedures` | — | `A1Cresult`, `max_glu_serum` |
| Medicació | `num_medications`, `oral_med_count`, `total_changes` | `change`, `diabetesMed` | `insulin` |

El CSV base és més ampli que el conjunt inicial del model. S’hi conserven `weight` i `payer_code` per descriure’n les dades absents, però s’exclouen dels predictors per la proporció elevada d’absents i, en el cas de `payer_code`, per la seva rellevància clínica directa limitada. `examide` i `citoglipton` són constants a la cohort elegible. Els fàrmacs orals individuals s’ometen de la selecció inicial perquè el tractament oral ja hi està representat pels dos recomptes.

S’exclouen `total_visits` i `total_procedures` perquè els components ja són predictors. Afegir un total amb tots els seus components pot introduir dependència lineal exacta. També s’omet `medication_complexity`, una ràtio de `num_medications` i `time_in_hospital`, i les representacions derivades de laboratori, perquè dupliquen informació dels camps seleccionats. `diabetesMed` es manté com a indicador global de tractament. La seva relació lògica amb els estats d’insulina i el recompte oral és compatible amb un disseny de rang complet, tal com mostra el diagnòstic del 03.

## 4. Particions i preprocessament

### 4.1 Particions per pacient

La predicció i l’avaluació tenen com a unitat l’ingrés. La unitat d’assignació a una partició és el pacient. Això evita que el model s’avaluï amb ingressos de pacients dels quals ja ha vist altres episodis durant l’ajust. El 03 ordena les files per `encounter_id` per donar una entrada reproduïble a `StratifiedGroupKFold`. L’algorisme genera set folds amb barreja i llavor 42, procurant mantenir les proporcions de les tres classes sota la restricció d’agrupar per pacient.

| Partició | Folds | Ingressos | Pacients |
| --- | --- | ---: | ---: |
| `train` | 2–6 | 70.960 | 49.587 |
| `validation` | 0 | 14.192 | 10.242 |
| `test` | 1 | 14.191 | 10.161 |

Dins de `train` ja s’han assignat cinc folds interns, també estratificats i agrupats per pacient, amb llavor 42. En cada iteració de validació creuada s’ajusten amb els altres quatre folds totes les transformacions que aprenen de les dades, incloent-hi les agrupacions, les imputacions, els nivells de codificació, l’escalat i l’eliminació de constants. El fold reservat es transforma amb les regles d’aquell ajust.

### 4.2 Transformacions apreses

Per preparar els dissenys actuals, les regles s’aprenen amb `train` i s’apliquen a `validation`. Les especialitats amb menys de **500 ingressos** d’ajust i els codis de cadascun dels tres camps administratius amb menys de **15 pacients diferents** s’agrupen a `Other`. Són llindars pragmàtics per reduir el nombre de nivells amb poc suport. Comptar pacients en els camps administratius evita que els ingressos repetits d’uns pocs individus facin passar un codi per ben representat. Els nivells existents `Missing` i `Other` queden exempts de l’agrupació.

| Decisió | Disseny estadístic | Disseny per a arbres |
| --- | --- | --- |
| Imputació | Mediana d’ajust per a numèriques, moda per a binàries i `Missing` per a categòriques absents. | Mateixes regles. |
| Codificació categòrica | *One-hot* amb el nivell més freqüent després d’agrupar i imputar com a referència. En cas d’empat, es tria el primer en ordre lexicogràfic. | *One-hot* amb un indicador per a cada nivell observat durant l’ajust. |
| Categoria nova | S’envia a `Other` quan aquest nivell ha aparegut durant l’ajust. Si no hi ha `Other`, es fa servir la referència de la variable. | Mateixa regla per a `Other`. Si no hi ha `Other`, el bloc d’indicadors de la variable és tot de zeros. |
| Escalat i constants | `StandardScaler` centra i escala les 11 numèriques amb els paràmetres d’ajust. Es treuen les columnes constants al disseny d’ajust. | Les variables mantenen l’escala original i es conserven les columnes constants. |

Si `Missing` apareix per primera vegada a les dades noves, s’aplica directament la referència al disseny estadístic i el bloc de zeros al d’arbres, fins i tot si hi ha un `Other` conegut. En el disseny estadístic, el recurs a la referència assigna al nivell nou la mateixa contribució que al nivell de referència. Les dues matrius són denses. El disseny estadístic vigent té 94 predictors transformats i és de rang complet amb l’intercept. El disseny per a arbres té 105 columnes. [Funcions de preprocessament](../src/preprocessing.py)

**Absents administratius i reproductibilitat.** El 01 converteix els codis administratius d’absència en valors absents i passa les tres columnes a text amb `astype("string")`. Això preserva els absents, que s’escriuen com a camps buits al CSV, i manté el text dels codis vàlids. El 03 llegeix els camps buits com a absents i els codifica amb `Missing`. La prova d’exportació comprova aquest recorregut amb els codis 5, 18 i 9 i verifica que el literal de laboratori `None` es conserva.

### 4.3 Reconstrucció de les entrades

Es parteix de `data/processed/df_processed_all_encounters.csv` i de `data/processed/modeling/partition_manifest.csv`. El manifest té una fila per pacient amb el fold mestre, la partició i, per a `train`, el fold intern `cv_fold`. Es llegeix el CSV amb les opcions del 03 per preservar el literal `None` del laboratori i llegir els codis administratius com a text. S’assignen la partició i el fold intern per `patient_nbr` mantenint l’ordre original de les files. Amb `fit_preprocessing()` s’ajusten les regles sobre les files d’entrenament, amb l’identificador disponible per comptar el suport administratiu, i amb `transform_data()` s’apliquen a les files d’avaluació.

`statistical_inputs.csv` reuneix les matrius estadístiques de `train` i `validation` amb `encounter_id`, `patient_nbr`, `readmitted` i `split`. Els identificadors permeten alinear cada predicció amb l’ingrés corresponent. L’intercept diagnòstic del 03 queda fora del CSV. L’script d’ajust l’afegeix quan construeix la matriu de disseny.

## 5. Models estadístics de referència

Els dos GEE multinomials nominals s’han ajustat amb `multgee::nomLORgee()` sobre `train`. Comparteixen covariables, intercept, contrasts i pacient com a clúster. Estimen probabilitats marginals de les tres classes en funció dels predictors. Els errors estàndard robustos de tipus *sandwich* agrupats per pacient i els intervals de Wald del 95% permeten fer inferència sobre els coeficients tenint en compte la dependència intrapacient. Les ocasions es numeren dins de cada pacient a partir de l’ordre d’`encounter_id`.

- **`independence`** fa servir una associació de treball nul·la entre dos ingressos del mateix pacient. La covariància robusta continua agrupada per pacient. Els intercepts s’inicialitzen amb els logaritmes de les ràtios de prevalences de `train` respecte de la classe 2 i els pendents comencen a zero.
- **`time.exch`** permet associació dins del pacient i fa servir el mateix patró d’*odds ratios* locals per a tots els parells de posicions dins del clúster. Els *odds ratios* locals poden diferir segons les categories del resultat. La distància temporal real entre episodis queda fora d’aquesta estructura. L’ajust s’inicialitza amb els coeficients convergits d’`independence`.

Els dos ajustos han convergit. Comparar-los sobre els mateixos ingressos de validació permet examinar la sensibilitat de les prediccions a l’estructura d’associació de treball. [Script d’ajust](../src/GEE_baseline.R) · [Documentació de `multgee`](https://cran.r-project.org/web/packages/multgee/vignettes/multgee_vignette.pdf)

La classe de referència és la **2**. Els coeficients descriuen els contrasts **0 vs. 2** i **1 vs. 2** en escala logarítmica. Exponenciar-los dona els *odds ratios* ajustats del contrast corresponent. Amb les altres covariables constants, l’*odds ratio* d’una numèrica estandarditzada correspon a un increment d’una desviació estàndard de `train`. El d’un indicador categòric compara el nivell amb la categoria de referència del predictor. Són associacions estimades.

Es va considerar el GEE ponderat per clúster (CWGEE) perquè a l’EDA la distribució del resultat varia segons el nombre d’ingressos elegibles del pacient. Si la mida del clúster és informativa (ICS), és a dir, si la distribució del resultat depèn de la mida un cop considerades les covariables, la ponderació inversa al nombre d’ingressos permet igualar el pes total dels pacients amb més episodis i amb menys. El patró descriptiu motiva la pregunta, però no estableix la presència d’ICS. La verificació formal i el CWGEE queden fora de l’abast del TFM. La possible ICS es conserva com a limitació i línia futura de recerca. L’avaluació vigent és per ingrés, sense pesos inversos pel nombre d’ingressos del pacient.

## 6. Avaluació feta i decisions pendents

### 6.1 Avaluació sobre validation

R obté les probabilitats dels dos GEE aplicant un *softmax* als predictors lineals dels contrasts i al valor zero de la classe de referència. El 04 alinea aquestes probabilitats amb el resultat observat mitjançant `encounter_id` i comprova la coincidència del pacient. El comparador assigna a cada ingrés les mateixes tres probabilitats, iguals a les prevalences de classe a `train`. Amb la regla `argmax`, es prediu la classe amb la probabilitat més alta. En el comparador això dona sempre la classe majoritària de `train`. [Avaluació dels GEE](../notebooks/04_GEEs_Baselines.ipynb)

- **Classificació.** L’*accuracy*, la *balanced accuracy* i l’F1 macro resumeixen els encerts i el rendiment entre classes. La precisió, la sensibilitat, l’F1 i el nombre de casos observats es presenten per classe. Les matrius de confusió mostren recomptes i proporcions dins de cada classe observada.
- **Discriminació.** Les corbes ROC i precisió–sensibilitat comparen cada classe amb les altres dues (*one-vs-rest*) a partir de la probabilitat corresponent. Es calcula ROC-AUC i *Average Precision* per classe i la mitjana macro de totes dues mètriques. La corba precisió–sensibilitat ajuda a interpretar la discriminació d’una classe minoritària com la 1.
- **Qualitat de les probabilitats i calibratge.** La pèrdua logarítmica penalitza assignar poca probabilitat a la classe observada. El Brier multiclasse promitja, per ingrés, la suma dels tres errors quadràtics de probabilitat. També es calcula el Brier de la classe 1. La corba de calibratge de la classe 1 compara la probabilitat mitjana predita amb la proporció observada en els intervals ocupats d’una graella de deu intervals d’igual amplada. Els recomptes i l’histograma indiquen on es concentren les prediccions i ajuden a interpretar els intervals amb poc suport. La corba avalua les probabilitats tal com s’han calculat. Un recalibratge seria un ajust addicional que les modificaria.

A `validation`, els dos GEE tenen una *Average Precision* de la classe 1 de prop de 0,218, davant de 0,114 per al comparador. Amb `argmax`, `independence` identifica 47 casos i `time.exch` n’identifica 37, dels 1.616 casos de classe 1. El resultat il·lustra la diferència entre ordenar els ingressos segons el risc i classificar-los amb una regla concreta. La comparació de les dues estructures és descriptiva en aquesta partició.

### 6.2 Optimització interna del GEE

El 04b utilitza el GEE nominal multinomial amb `time.exch`, pacient com a clúster i classe 2 com a referència. Manté la tolerància de convergència de `1e-6` i el màxim de 60 iteracions. A conserva els 25 predictors inicials. F representa el laboratori amb disponibilitat i gravetat ordinal. G representa el laboratori amb disponibilitat i un indicador de resultat elevat. S’exclouen els indicadors dels fàrmacs orals individuals pel poc suport d’alguns nivells. Incloure’ls amb els recomptes derivats o sumar el total de visites als seus components introdueix dependències lineals exactes. [Notebook d’optimització](../notebooks/04b_GEE_Optimization.ipynb)

Abans d’agrupar els nivells poc freqüents, es combinen els tipus d’ingrés `7` (trauma) i `1` (urgències). El tipus `4` («Newborn») passa a `Missing` com a tipus indeterminat perquè sis dels set ingressos amb aquest codi a `train` corresponen a adults. Els tipus d’alta `24` i `3` s’agrupen com a destinació a un centre de cures d’infermeria i es perd el detall de certificació. Les recodificacions es van decidir explorant tot `train` i s’apliquen als dos costats de cada fold. Abans del canvi, el nivell `Other` del tipus d’ingrés no contenia la classe `<30` en excloure el fold 1 ni la classe `>30` en excloure el fold 3. Això donava una direcció de separació quasi-completa. Amb les recodificacions, els nivells observats dels efectes principals tenen suport en les tres classes als cinc subconjunts d’ajust. Durant la cerca es registren el suport per classe, el rang i el nombre de condició amb l’intercept per als dissenys utilitzats. [Diccionari de codis](../data/raw/IDS_mapping.csv)

S’exploren tres blocs de transformacions. El primer substitueix els termes lineals d’edat, estada, medicació, procediments de laboratori i nombre de diagnòstics per splines naturals de 3 o 4 graus de llibertat o per una B-spline cúbica de 4. El segon aplica `log1p` als tres recomptes de visites, opcionalment amb indicadors de recompte positiu. El tercer afegeix el bloc d’interaccions d’utilització, el clínic o tots dos. Cada interacció inclou els productes de les columnes transformades de la parella i conserva els efectes principals.

1. **Exploració individual.** S’ajusten les nou especificacions de cada conjunt A, F i G al fold 0 intern de `train`. Inclouen el disseny base i les alternatives d’un sol bloc. El fold 0 es va fixar abans de la cerca.
2. **Combinació.** Dins de cada conjunt, es pren la millor alternativa vàlida de cada bloc si supera estrictament l’AP de la classe 1 del seu disseny base. Es prova una combinació nova per conjunt quan escau. Un disseny base fallit deixa el conjunt sense proposta combinada, però les seves alternatives vàlides encara poden passar a la llista curta.
3. **Validació creuada de la llista curta.** Les cinc millors configuracions vàlides segons l’AP de la classe 1 passen als quatre folds restants i es recupera el resultat del fold 0. En cas d’empat es manté l’ordre de les configuracions al notebook. Es requereixen cinc ajustos vàlids per reconstruir les prediccions OOF completes. Es calculen l’AP de la classe 1, la log loss multiclasse i el Brier de la classe 1 sobre el conjunt OOF i com a mitjana dels folds.

Aquesta cerca de fins a 50 ajustos redueix el cost del producte cartesià i permet avaluar l’aportació de cada bloc abans de combinar-los. Pot deixar fora combinacions amb millores que només apareixen conjuntament. Les mètriques OOF serveixen per a la comparació interna i poden ser optimistes perquè el fold 0 també determina la llista curta. Els 47 ajustos han convergit. La primera fase aporta 27 ajustos, la segona recupera els tres dissenys base i la tercera afegeix 20 ajustos. Els cinc candidats tenen prediccions OOF completes. G amb interaccions clíniques lidera l’AP mitjana de la classe 1 (0,212966). La selecció manual provisional és G lineal amb recomptes originals i sense interaccions (0,212742). La diferència de 0,000225 en AP mitjana motiva prioritzar la parsimònia.

La regla de decisió s’ajusta amb les probabilitats OOF de la selecció i la mateixa graella que a CatBoost i Random Forest. Es maximitza la *balanced accuracy* dins del límit d’un punt percentual de pèrdua d’*accuracy* respecte d’*argmax*. Els desempats es fan pel *recall* de la classe 1 i per l’*accuracy*. Els pesos provisionals `NO`, `<30` i `>30` són 1, 2,5 i 1,25. A OOF augmenten el *recall* de la classe 1 del 2,08% al 13,77%, amb una pèrdua d’*accuracy* de 0,93 punts i una baixada de precisió del 37,58% al 28,78%. Els pesos s’apliquen als scores de decisió i es conserven les probabilitats originals.

El reajustament del GEE seleccionat està preparat amb tot `train` i queda pendent d’execució. [Selecció i regla OOF al 04b](../notebooks/04b_GEE_Optimization.ipynb)

### 6.3 Decisions pendents

- Desenvolupar i comparar els models d’aprenentatge automàtic amb els folds interns de `train`. Els algorismes i les configuracions encara s’han de concretar.
- Confirmar la selecció definitiva del GEE i comparar posteriorment els models amb el mateix protocol d’avaluació.
- Fixar el protocol si es decideix aplicar un llindar específic a la classe 1 o recalibrar les probabilitats, inclosa la separació entre les dades que s’utilitzin per prendre aquestes decisions i les d’avaluació final.
- Concretar el reajust final amb `train + validation`, un cop fixades les decisions metodològiques. El conjunt `test` queda reservat per a l’avaluació final dels models.
