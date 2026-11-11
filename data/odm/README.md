# Wastewater monitoring data

The SARS-CoV-2 (N1) and PMMoV measurements come from the authors' wastewater monitoring programme, recorded in the Ontario Data Model template (ODM v1.2.1, 2020–2024). The template workbook is not included: it also holds the programme's contact records. Which measurements, and which files derived from them, will be released is to be decided. `scenarios/read_xlsx.py` reads the workbook when it is placed here as `OntarioDataTemplate_ODM1.xlsx`.

## Sites used, and where they sit in the network

| ODM site | What | Network location | Notes |
|---|---|---|---|
| GRWY | Greenway plant influent, 24 h time-proportional composites (`cpTP24h`) | WT6011 (plant inlet) | Sampled on the combined influent of both inlets, the main headworks and the south (Westminster) inlet. |
| VICT | Victoria Hospital, `cpTP24h` composites | OS911 (OBJECTID 100536, GIS_ID 10538394) | The only sanitary maintenance hole in the parking lot where the sampler is. |
| UNHO | University Hospital, Moore swabs | not located | A passive sampler, not comparable with composites; not used. |

**VICT at OS911.** OS911 is a private maintenance hole on the Base Line Rd boulevard, 45 m from the ODM site point.
- In the GIS, no pipe flows into it (PipesIn 0); its lid elevation and depth are 0, that is, missing; and its construction date is a placeholder (1753). Its one outflow is the private 300 mm pipe 139890 to OS1521 (34 m, PDC_Count 0). Below that, the flow runs north on Fairview Ave through OS912, OS913, … into zone Z09, and reaches the plant through the Ridout St trunk.
- What reaches OS911 comes from private connections that are not mapped, presumably from hospital buildings. The main campus private system (OS888 → … → OS894) discharges separately at OS894 → OS895, so the VICT sampler probably sees part of the hospital, not all of it.
- In the model, OS911 carries no population or sanitary load (PDC 0), only a little infiltration. A hospital load there would have to be added explicitly to compare the model with the VICT data.

Map: `scenarios/odm/victoria_hospital_sewers.png`.
