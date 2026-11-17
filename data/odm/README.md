# Wastewater monitoring data

The SARS-CoV-2 and PMMoV measurements come from the authors' wastewater monitoring program, recorded in the Ontario Data Model template (ODM v1.2.1, 2020–2024). They are released here as an extract under CC BY 4.0, written by `scenarios/odm_extract.py` from the template workbook. The workbook itself is not included, because it also holds the program's contact records; the script reads it when it is placed here as `OntarioDataTemplate_ODM1.xlsx`. Every analysis reads the extract, through `scenarios/odm_noise.load()` and `load_flows()`.

| File | Content |
|---|---|
| `odm_measurements.csv` | Every 24 h time-proportional composite (`cpTP24h`) measured in gene copies per litre for SARS-CoV-2 N1 (`covN1`) and N2 (`covN2`) and PMMoV (`nPMMoV`), at the 12 sites of the workbook, one row per qPCR result: `sampleID`; `siteID`; `date`, the end of the composite; `analysisDate`, as recorded, an Excel serial day (the laboratory did not record it before December 2022, and then it is usually the sample date); `assayMethodID`, the RNA extraction method; `type`, the target; `index`, the replicate within the sample; `value`, gene copies per litre; and `qualityFlag` (ND, not detected; UJ, estimated). |
| `odm_flows.csv` | The daily flow recorded with the samples (ODM sheet 8 - SiteMeasure, type `wwFlow`), one row per record as in the workbook: `siteID`, `date`, and `value` in m³/d. |

Left out of the extract: the contact, reporter, and laboratory records, free-text notes, and the influenza and RSV targets, which no analysis uses. Results computed from the extract are identical to those computed from the workbook.

## Sites used, and where they sit in the network

| ODM site | What | Network location | Notes |
|---|---|---|---|
| GRWY | Greenway plant influent, 24 h time-proportional composites (`cpTP24h`) | WT6011 (plant inlet) | Sampled on the combined influent of both inlets, the main headworks and the south (Westminster) inlet. |
| VICT | Victoria Hospital, `cpTP24h` composites | OS911 (OBJECTID 100536, GIS_ID 10538394) | The only sanitary maintenance hole in the parking lot where the sampler is. |
| UNHO | University Hospital, Moore swabs | not located | A passive sampler, not comparable with composites; not used. |

The other ten sites in the extract are treatment-plant influents, `cpTP24h` composites, used only for the noise analyses: four other London plants (ADEL, OXFO, POTT, and VXHL), in the cross-site and batch checks and the noise scaling, and six plants of other Southwestern Ontario communities (CALE, HAGR, POED, SARN, SIMC, and WDSTK), in the noise scaling, whose approximate populations are in `scenarios/noise_scaling.py`. UNHO is not in the extract, since it has no composites.

**VICT at OS911.** OS911 is a private maintenance hole on the Base Line Rd boulevard, 45 m from the ODM site point.
- In the GIS, no pipe flows into it (PipesIn 0); its lid elevation and depth are 0, that is, missing; and its construction date is a placeholder (1753). Its one outflow is the private 300 mm pipe 139890 to OS1521 (34 m, PDC_Count 0). Below that, the flow runs north on Fairview Ave through OS912, OS913, … into zone Z09, and reaches the plant through the Ridout St trunk.
- What reaches OS911 comes from private connections that are not mapped, presumably from hospital buildings. The main campus private system (OS888 → … → OS894) discharges separately at OS894 → OS895, so the VICT sampler probably sees part of the hospital, not all of it.
- In the model, OS911 carries no population or sanitary load (PDC 0), only a little infiltration. A hospital load there would have to be added explicitly to compare the model with the VICT data.

Map: `scenarios/odm/victoria_hospital_sewers.png`.
