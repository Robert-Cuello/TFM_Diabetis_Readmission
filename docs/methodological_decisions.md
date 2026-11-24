# Decisions metodològiques

## 1. Objectiu i variable resposta

L’objectiu del TFM és estimar, en el moment de l’alta hospitalària, la probabilitat de readmissió en menys de 30 dies en el conjunt de dades *Diabetes 130-US Hospitals*. Provisionalment, es mantenen les tres classes de `readmitted`.

- `NO` — cap readmissió registrada.
- `<30` — readmissió en menys de 30 dies. La probabilitat d’aquesta classe és la que es vol estimar.
- `>30` — readmissió després de 30 dies.

Els predictors s’han de limitar a la informació disponible en el moment de l’alta.

## 2. Cohort, identificadors i particions

Es conserven **tots els ingressos elegibles**. S’exclouen els episodis que acaben en defunció o en alta a cures pal·liatives (*hospice*). El DOCX justifica aquesta exclusió perquè incloure aquests episodis en la categoria sense readmissió registrada pot esbiaixar la comparació. El document també vincula el criteri amb la comparabilitat amb l’article de referència i amb l’interès per la qualitat assistencial i el maneig de la diabetis.

Es conserva `patient_nbr` com a identificador del pacient. Els ingressos d’un mateix pacient poden estar correlacionats i han de quedar junts en totes les particions de validació. `patient_nbr` i `encounter_id` queden exclosos dels predictors. Interpretar `encounter_id` com a ordre cronològic és una suposició no verificada. Qualsevol ús d’aquest identificador per construir variables històriques requerirà justificar aquesta suposició i explicitar-ne la limitació.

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
- **Variables descartades.** `weight` té prop d’un 96% de valors absents. El DOCX justifica l’exclusió de `payer_code` per l’elevada proporció de valors absents i la rellevància clínica limitada que li atribueix. `examide` i `citoglipton` tenen un únic valor, `No`, i no aporten variància. El DOCX anomena aquesta última variable `citagliptin`, mentre que el notebook utilitza `citoglipton`.

## 5. Variables derivades i multicol·linealitat

El DOCX identifica redundància potencial en els recomptes de medicació i de canvis, i en les tres representacions de cada prova de laboratori (`*_measured`, `*_level` i `*_high`). Per als agregats, el DOCX indica selecció manual. El document es refereix a `diabetis_med_count`, mentre que el notebook calcula `oral_med_count`.

Hi ha col·linealitat exacta quan una columna del model es pot expressar com una combinació lineal exacta d’altres. Per exemple, `total_visits` és la suma dels tres recomptes de visites, de manera que incloure el total i tots els components crea aquesta dependència. Una correlació elevada indica que dues variables tendeixen a variar conjuntament i pot afectar l’estabilitat dels coeficients. La redundància entre les representacions de laboratori s’ha d’examinar tenint en compte la codificació amb què entren al model.

Per a la regressió logística, el DOCX planteja dues opcions que continuen obertes.

- **Regularització L1 (Lasso).** Incorporar les variables derivades i deixar que la penalització en seleccioni un subconjunt en funció de les dades.
- **Selecció manual amb criteri clínic.** Escollir una representació per domini segons la literatura per facilitar la interpretació dels coeficients. El DOCX posa `a1c_high` com a exemple, sense fixar l’elecció final.

El DOCX plantejava aplicar `StandardScaler` a `medication_complexity` perquè és una ràtio. El fet que sigui una ràtio no justifica per si sol l’escalat. La decisió dependrà dels requisits de cada algorisme. Si s’aplica `StandardScaler`, s’ajustarà amb les dades d’entrenament.

## 6. Models previstos i avaluació

El GEE multinomial és un model estadístic de referència previst. Es preveu comparar els models estadístics amb diversos algorismes d’aprenentatge automàtic. La implementació formal del CWGEE multinomial i els detalls de la seva ponderació queden pendents de verificació. Passar pesos a `NominalGEE` és insuficient per establir que l’ajust correspon a un CWGEE multinomial.

Es compararan models ponderats i no ponderats. La ponderació de cada ingrés amb `sample_weight = 1/n_i`, on `n_i` és el nombre d’ingressos del pacient `i`, és una estratègia prevista per estudiar. L’adopció d’aquesta ponderació queda oberta.

S’avaluarà el rendiment per ingrés i també amb ponderació per pacient. La ponderació de les mètriques d’avaluació, la ponderació de mostres durant l’ajust i l’especificació d’un GEE o CWGEE són decisions metodològiques diferents.

En la nova cohort, els tests bivariants convencionals que assumeixen independència de les observacions requereixen adaptar la inferència a l’agrupació per pacient abans d’aplicar-los. Els ingressos repetits d’un mateix pacient poden estar correlacionats.
