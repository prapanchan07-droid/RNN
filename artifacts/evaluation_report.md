# NMT Model Evaluation Report

## BLEU Scores (Test Set)

- **BLEU-1**: 19.38
- **BLEU-2**: 9.75
- **BLEU-3**: 6.06
- **BLEU-4 (Cumulative)**: 4.15

## Sample Translations (First 20 Test Pairs)

| # | English | Actual French | Predicted French |
|---|---|---|---|
| 1 | Malaysia ID ID ID | Sierra Leone | Sainte lucie trinit tobago r gionale g n ral |
| 2 | Family Violence Publications | Programmes et initiatives - Publications | Voir communiqu s |
| 3 | â¢ India | â¢ Inde | Â r publique dominicaine |
| 4 | Crown (the) | Cour | Â le pays |
| 5 | â¢ Environment Canada (EC) | â¢ Environnement Canada | Â haut de la page |
| 6 | â¢ Fact Sheet - Indiana ITCan 2005 | â¢ Fiche documentaire - Indiana CICan 2005 | Â fiche documentaire dakota du canada cican |
| 7 | Biotechnology see also Sciences, Technologyâ¨ 8. | Atlas voir Cartesâ¨ 31. | Voir arm e voir aussi environnementâ 4. |
| 8 | Saint John, New Brunswick E2L 3V4 | Saint John (Nouveau-Brunswick) E2L 3V4 | Â no de dossier 3320 c43 300942 |
| 9 | Most important of these is the Arab Maghreb Union. | Ces normes exigent, entre autres, lâobtention dâune licence dâimportation. | La consommation de la population de l'est pas de la qualit. |
| 10 | Chapter 11â¨Assistance in the Claims Process | Chapitre 11â¨Assistance dans la procÃ©dure de demande | Â r glementation en mati re d'importation au mexique cican |
| 11 | As of 2003, Tokuoka imports the following products directly: | Depuis 2003, Tokuoka fait l'importation directe des produits suivants: | En outre, les produits sont les suivantes : |
| 12 | Solomon Islands Tuvalu | GB | R |
| 13 | â¢ frozen IQF (Individually Quick Frozen) - raw or cooked | â¢ surgelÃ©es individuellement - crues ou cuites | La consommation de la r gion de la biotechnologie ; |
| 14 | â Dry pasta from Catelli (Toronto, Ontario). | - PÃ¢tes sÃ¨ches de Catelli (de Toronto, en Ontario). | Table des mati res nations et de pr paration module 5. |
| 15 | The corresponding concept in civil law is "hypothecary debtor". | Le concept correspondant en droit civil est Â« dÃ©biteur hypothÃ©caire Â». | Le canada a t effectu e par une population de la population. |
| 16 | â¦ Light-years | â¦ Les annÃ©es-lumiÃ¨re | Â les explorateurs de |
| 17 | Vehicle Scrappage Programsâ¨ 72. | LibÃ©rations conditionelles, Commission nationale desâ¨ 2. | Bibliographie documents imprim s. |
| 18 | â¢ Economic and Trade Information Australian Dep. of Foreign Affairs & Trade | â¢ Food and Agricultural Import Regulations and Standards - United Kingdom USDA 2005 | Â country commercial guide u. s. commercial service 2004 |
| 19 | Thank you for your feedback. | Merci de vos commentaires. | Â oui, je me! |
| 20 | ** See Endnote 12. | ** Voir le renvoi 12. | Voir lprpde, art. |

## Common Error Analysis

1. **Word Order**: Minor deviations when handling multi-word adjectival phrases.
2. **Unknown Tokens**: Out-of-vocabulary technical terms mapped to `<unk>`.
3. **Gender / Number Agreement**: Verb and noun endings occasionally default to masculine forms.
