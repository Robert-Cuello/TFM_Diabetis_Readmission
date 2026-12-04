# Decisions metodològiques

El fitxer `Decisions metodològiques.docx` es conserva com a document històric. Les seves propostes corresponen a diferents etapes del TFM.

## 1. Objectiu i variable resposta

L’objectiu del TFM és estimar, en el moment de l’alta hospitalària, la probabilitat de readmissió en menys de 30 dies en el conjunt de dades *Diabetes 130-US Hospitals*. Provisionalment, es mantenen les tres classes de `readmitted`.

- `NO` — cap readmissió registrada.
- `<30` — readmissió en menys de 30 dies. La probabilitat d’aquesta classe és la que es vol estimar.
- `>30` — readmissió després de 30 dies.

Els predictors s’han de limitar a la informació disponible en el moment de l’alta.

## 2. Cohort, identificadors i particions

Es conserven **tots els ingressos elegibles**. S’exclouen els episodis que acaben en defunció o en alta a cures pal·liatives (*hospice*). El DOCX justifica aquesta exclusió perquè incloure aquests episodis en la categoria sense readmissió registrada pot esbiaixar la comparació. El document també vincula el criteri amb la comparabilitat amb l’article de referència i amb l’interès per la qualitat assistencial i el maneig de la diabetis.

Es conserva `patient_nbr` com a identificador del pacient. Els ingressos d’un mateix pacient poden estar correlacionats i han de quedar junts en totes les particions de validació. `patient_nbr` i `encounter_id` queden exclosos dels predictors. Per al GEE, s’assumeix que `encounter_id` segueix l’ordre cronològic dins de cada pacient. Aquesta assumpció queda sense verificar i s’utilitza per obtenir la posició de cada ingrés dins del pacient. El conjunt de dades no proporciona els intervals temporals entre ingressos.

### Contradiccions amb el DOCX original

- El DOCX indicava que es conservava només el primer ingrés de cada pacient. La decisió vigent és conservar tots els ingressos elegibles. El criteri anterior es justificava per la comparabilitat amb la literatura i per evitar que seleccionar l’últim ingrés afavorís pacients amb més seguiment o comorbiditats. El DOCX també advertia que es podia perdre informació més actualitzada dels ingressos posteriors.
- El DOCX indicava que s’eliminava `patient_nbr` perquè era un identificador. La decisió vigent és conservar-lo per agrupar els ingressos i excloure’l dels predictors.

Qualsevol transformació de preprocés que aprengui dels registres s’ha d’ajustar exclusivament amb les dades d’entrenament.

## 3. Dades absents i variables categòriques

- **Especialitat mèdica.** Es conserva `Missing` a `medical_specialty` perquè l’absència d’informació pot reflectir la via d’ingrés. El criteri documentat agrupa a `Other` les especialitats amb menys de 500 registres per reduir la cardinalitat i afavorir l’estabilitat dels models. La reducció de 70 a 14 categories i el percentatge aproximat de l’1,3% consten al DOCX com a xifres de la preparació anterior i queden pendents de comprovar amb la cohort vigent.
- **Diagnòstics.** S’agrupen els codis ICD-9 per famílies per reduir la cardinalitat de `diag_1`, `diag_2` i `diag_3`. El DOCX justifica `Other` amb un llindar del 3,5% de l’article de referència. El notebook aplica una correspondència fixa de codis, de manera que el llindar documentat i la regla implementada s’han de descriure explícitament.
- **Proves de laboratori.** A `A1Cresult` i `max_glu_serum`, el valor `None` indica que el resultat no està disponible al conjunt de dades. Es preserva aquesta absència perquè pot contenir informació predictiva.

## 4. Edat, medicació i variables descartades

- **Edat.** Cada interval es representa pel seu punt mitjà per facilitar la interpretació en models lineals. El valor continua representant una franja d’edat.
- **Medicació.** En els fàrmacs orals, `Up` i `Down` s’agrupen en `Change` per la seva baixa freqüència. Es mantenen `No` i `Steady`. Per a la insulina es conserven els quatre estats perquè els augments i les reduccions de dosi tenen més representació.
- **Variables excloses del conjunt inicial.** `weight` té prop d’un 96% de valors absents. El DOCX justifica l’exclusió de `payer_code` per l’elevada proporció de valors absents i la rellevància clínica limitada que li atribueix. `examide` i `citoglipton` tenen un únic valor, `No`, i no aporten variància. El DOCX anomena aquesta última variable `citagliptin`, mentre que el notebook utilitza `citoglipton`. Les quatre variables es conserven al CSV base i a l’EDA.

## 5. Variables derivades i multicol·linealitat

El DOCX identifica redundància potencial en els recomptes de medicació i de canvis, i en les tres representacions de cada prova de laboratori (`*_measured`, `*_level` i `*_high`). Per als agregats, el DOCX indica selecció manual. El document es refereix a `diabetis_med_count`, mentre que el notebook calcula `oral_med_count`.

Hi ha col·linealitat exacta quan una columna del model es pot expressar com una combinació lineal exacta d’altres. Per exemple, `total_visits` és la suma dels tres recomptes de visites, de manera que incloure el total i tots els components crea aquesta dependència. Una correlació elevada indica que dues variables tendeixen a variar conjuntament i pot afectar l’estabilitat dels coeficients. La redundància entre les representacions de laboratori s’ha d’examinar tenint en compte la codificació amb què entren al model.

Per a la regressió logística, el DOCX planteja dues opcions que continuen obertes.

- **Regularització L1 (Lasso).** Incorporar les variables derivades i deixar que la penalització en seleccioni un subconjunt en funció de les dades.
- **Selecció manual amb criteri clínic.** Escollir una representació per domini segons la literatura per facilitar la interpretació dels coeficients. El DOCX posa `a1c_high` com a exemple, sense fixar l’elecció final.

El DOCX plantejava aplicar `StandardScaler` a `medication_complexity` perquè és una ràtio. El fet que sigui una ràtio no justifica per si sol l’escalat. La decisió dependrà dels requisits de cada algorisme. Si s’aplica `StandardScaler`, s’ajustarà amb les dades d’entrenament.

## 6. Models previstos i avaluació

El TFM compara un GEE multinomial nominal amb algorismes d’aprenentatge automàtic per predir el risc de readmissió en el moment de l’alta. La classe 1, readmissió en menys de 30 dies, és el resultat clínic principal dins del target de tres classes.

El model de referència s’ajusta amb `multgee::nomLORgee()` a R. Aquesta implementació substitueix l’opció inicial amb `statsmodels` després de verificar en dades sintètiques l’equivalència de l’estructura d’independència amb el logit multinomial no penalitzat i la viabilitat computacional de les dues estructures provades.

Es va considerar el CWGEE per abordar una possible mida informativa dels clústers (*informative cluster size*, ICS). A l’EDA, la distribució del target varia segons el nombre d’ingressos elegibles per pacient. Aquest patró descriptiu suggereix una possible relació entre la mida del clúster i el target. La presència d’ICS queda sense verificar. La verificació formal d’ICS i la implementació del CWGEE queden fora de l’abast del TFM. La possible presència d’ICS es documenta com a limitació metodològica i línia futura de recerca.

L’anàlisi predictiva i l’avaluació dels models es fan a nivell d’ingrés hospitalari. L’ajust del GEE té en compte l’agrupació dels ingressos per pacient.

En la nova cohort, els tests bivariants convencionals que assumeixen independència de les observacions requereixen adaptar la inferència a l’agrupació per pacient abans d’aplicar-los. Els ingressos repetits d’un mateix pacient poden estar correlacionats.

## 7. Preparació i validació per al modelatge

**Comprovacions prèvies.** El mapatge ICD-9 compara la categoria numèrica de tres dígits per tractar els decimals dels límits. Els recomptes orals consideren actius els estats `Steady` i `Change`, amb els absents exclosos. Les proves amb el CSV vigent han confirmat que les dues correccions preserven tots els diagnòstics, agregats, identificadors i etiquetes. A l’EDA, es preserva el literal `None` per mesurar l’associació entre el resultat original i l’indicador de disponibilitat.

**Cohorts i particions.** La cohort completa és la principal. El manifest mestre assigna els pacients amb set folds de `StratifiedGroupKFold`, amb barreja i llavor 42. El fold 0 és validació, l’1 és test i els altres cinc són entrenament. `partition_manifest.csv` conserva la partició principal i el fold intern a `cv_fold` per als pacients de train. Cada fold intern ajustarà un preprocessador nou a partir de les dades sense transformacions apreses. La cohort històrica es fa servir com a referència descriptiva a l’EDA. Es reprodueix seleccionant l’ingrés elegible amb el menor `encounter_id` per pacient, amb la cronologia sense verificar. El test queda reservat per a l’avaluació final.

**Predictors comuns.** El model de referència parteix dels 25 predictors inicials documentats a `03_Preprocessing.ipynb`. Es conserven per separat les tres posicions de diagnòstic, els resultats originals del laboratori i les quatre categories nominals d’`insulin`. L’edat es conserva com a punt mitjà numèric d’interval. El conjunt inicial exclou els fàrmacs orals individuals, les representacions derivades de laboratori i els agregats de visites, procediments i complexitat de medicació quan ja s’inclouen els seus components. `diabetesMed` expressa una regla lògica respecte a la insulina i el recompte oral en el CSV revisat. La seva inclusió es manté perquè la matriu inicial té rang complet.

**Preprocessament.** El llindar inicial d’especialitat mèdica és de 500 ingressos i el dels tres camps administratius és de 15 pacients diferents. El suport es calcula només amb les files d’ajust i els nivells per sota del llindar s’agrupen a `Other`. El llindar administratiu és una decisió pragmàtica de suport i estabilitat. La comprovació de separació queda pendent de l’ajust.

El pipeline estadístic usa medianes d’entrenament per imputar les numèriques quan cal, escalat de les numèriques seleccionades i moda d’entrenament per a les binàries amb valors absents. Aplica codificació *one-hot* amb el nivell modal d’entrenament com a referència i descarta columnes transformades constants al train. El pipeline d’arbres conserva totes les categories codificades i les numèriques sense escalat. Les categories desconegudes van a `Other` si té suport a l’ajust. En cas contrari, el pipeline estadístic fa servir la referència, i el d’arbres genera un bloc de zeros. Aquesta primera alternativa dona al valor desconegut la mateixa contribució que al nivell de referència. `Missing` manté el seu nivell quan té suport a l’ajust. Si el nivell `Missing` és nou, el pipeline estadístic fa servir la referència i el d’arbres genera un bloc de zeros. La categoria de laboratori `None` es preserva com a valor literal.

**Metadades i diagnòstics.** `statistical_inputs.csv` conté els predictors transformats de train i validation al costat dels identificadors d’ingrés i de pacient, el target i la partició. El 03 comprova el rang i el nombre de condició amb un intercept temporal. L’exportació conserva els predictors sense aquest intercept ni expansió multinomial. La mida del clúster és descriptiva i es pot recomptar per pacient a partir de la cohort.

**Reconstrucció de datasets derivables.** Carrega `df_processed_all_encounters.csv` amb les opcions de lectura del 03 per preservar el literal `None` i els codis administratius. Assigna `split` i `cv_fold` a cada ingrés a partir de `partition_manifest.csv` per `patient_nbr`, mantenint l’ordre original dels ingressos. Pots recuperar així les cohorts de cada partició i els predictors en brut. Per a la referència històrica, selecciona el menor `encounter_id` per pacient. La mida del clúster es pot calcular comptant els ingressos del pacient dins de la cohort i partició corresponents.

Per reproduir les matrius, utilitza les llistes de predictors del 03 i ajusta `fit_preprocessing()` amb train, incloent-hi `patient_nbr` per comptar el suport administratiu. Aplica `transform_data()` a validation amb el mateix ajust. Conserva els identificadors i el target al costat de les matrius per alinear-los. Dins de cada fold intern, ajusta el preprocessament de nou amb els altres folds i aplica’l al fold reservat. Les files de test es poden recuperar amb el manifest quan arribi l’avaluació final.

## 8. Primer model GEE multinomial

El notebook `04_GEEs_Baselines.ipynb` llegeix `statistical_inputs.csv`, que conserva la partició mestra i les 94 columnes transformades del 03. A `src/GEE.R`, la fórmula hi afegeix un intercept i `nomLORgee()` ajusta els dos contrasts, 0 vs. 2 i 1 vs. 2, amb errors estàndard robustos per pacient. S’ajusta primer l’estructura `independence`, amb independència de treball entre ingressos. L’estructura `time.exch` utilitza una estructura comuna d’odds ratios locals per parell de posicions i s’inicialitza amb els coeficients d’independència.

Les probabilitats de validació es reconstrueixen en R a partir dels coeficients amb un softmax estable i es guarden amb els identificadors. S’alineen amb el target original en Python. La regla inicial és `argmax`. El comparador ingenu utilitza les prevalences de train. El Brier multiclasse és la mitjana de la suma dels tres errors quadràtics per ingrés. El test queda reservat per a l’avaluació final.

Per reproduir l’ajust cal tenir R disponible com a `Rscript` i instal·lar multgee des de CRAN amb `install.packages("multgee")`. La sessió d’R i els paquets carregats queden registrats a `r_session_info.txt`. Els models, els coeficients, les prediccions, les mètriques i les figures es desen sota `data/processed/modeling/gee_baseline/`. El notebook 04 reutilitza per defecte els ajustos desats. L’opció `REFIT_GEE` permet tornar-los a ajustar explícitament.
